"""Calcule les signatures d'iridescence à partir des images macro préparées."""

from fractions import Fraction
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
PREPARED_CSV = PROJECT / "data" / "macro_prepared" / "prepare_macro.csv"
OUTPUT_CSV = PROJECT / "data" / "macro_signatures.csv"
OUTPUT_PLOT = PROJECT / "data" / "macro_signatures.png"

DARK_THRESHOLD = 8
SATURATION_THRESHOLD = 247
GLOBAL_TRAIN_RATIO = 0.30
INDIVIDUAL_3_RATIO = 0.15


def exposure_seconds(value):
    if pd.isna(value):
        return np.nan
    try:
        return float(Fraction(str(value).strip()))
    except (ValueError, ZeroDivisionError):
        return np.nan


def linearize_srgb(image):
    pixels = image.astype(np.float32) / 255.0
    linear = np.where(
        pixels <= 0.04045,
        pixels / 12.92,
        ((pixels + 0.055) / 1.055) ** 2.4,
    )
    return linear.astype(np.float32)


def usable_pixel_mask(image):
    gray = image.mean(axis=2)
    return (gray >= DARK_THRESHOLD) & (gray <= SATURATION_THRESHOLD)


def threshold_for_individual(individu):
    return INDIVIDUAL_3_RATIO if int(individu) == 3 else GLOBAL_TRAIN_RATIO


def image_metrics(image, exposure):
    usable = usable_pixel_mask(image)
    if usable.mean() < threshold_for_individual(image.individu if hasattr(image, "individu") else 0):
        return None

    linear = linearize_srgb(image)
    radiance = linear / exposure
    rgb_usable = radiance[usable]
    if rgb_usable.shape[0] == 0:
        return None

    red, green, blue = rgb_usable.mean(axis=0)

    rgb8 = np.clip(rgb_usable * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(rgb8.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)

    saturation = hsv[:, 1].astype(np.float32) / 255.0
    value = hsv[:, 2].astype(np.float32) / 255.0
    hue = hsv[:, 0].astype(np.float32) * 2.0 * np.pi / 180.0

    weighted_hue = np.nan
    weight = saturation + 1e-6
    if weight.sum() > 0:
        weighted_hue = np.arctan2(
            np.sum(np.sin(hue) * weight),
            np.sum(np.cos(hue) * weight),
        )
        if weighted_hue < 0:
            weighted_hue += 2.0 * np.pi

    return {
        "luminosite_lineaire": float(rgb_usable.mean(axis=0).mean()),
        "saturation_moyenne": float(saturation.mean()),
        "teinte_degres": float(np.degrees(weighted_hue) if np.isfinite(weighted_hue) else np.nan),
        "rouge_moyen": float(red),
        "vert_moyen": float(green),
        "bleu_moyen": float(blue),
        "ratio_pixels_exploitables": float(usable.mean()),
    }


def load_signatures():
    df = pd.read_csv(PREPARED_CSV)
    records = []

    for _, row in df.iterrows():
        image = cv2.imread(str(row["prepared_path"]), cv2.IMREAD_COLOR)
        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        exposure = exposure_seconds(row["vitesse_obturation_(s)"])
        if not np.isfinite(exposure) or exposure <= 0:
            continue

        usable = usable_pixel_mask(image)
        ratio = float(usable.mean())
        threshold = threshold_for_individual(row["individu"])
        if ratio < threshold:
            continue

        rgb_usable = linearize_srgb(image)[usable] / exposure
        if rgb_usable.size == 0:
            continue

        rgb8 = np.clip(rgb_usable * 255.0, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(rgb8.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)

        saturation = hsv[:, 1].astype(np.float32) / 255.0
        hue = hsv[:, 0].astype(np.float32) * 2.0 * np.pi / 180.0
        weight = saturation + 1e-6

        if weight.sum() > 0:
            hue_circ = np.arctan2(
                np.sum(np.sin(hue) * weight),
                np.sum(np.cos(hue) * weight),
            )
            if hue_circ < 0:
                hue_circ += 2.0 * np.pi
            hue_degres = float(np.degrees(hue_circ))
        else:
            hue_degres = np.nan

        records.append({
            "jeu": row["jeu"],
            "individu": int(row["individu"]),
            "classe": row["classe"] if pd.notna(row["classe"]) else "Test",
            "ordre": row["ordre"] if pd.notna(row["ordre"]) else "Test",
            "angle_illumination": float(row["angle_illumination"]),
            "luminosite_lineaire": float(rgb_usable.mean()),
            "saturation_moyenne": float(saturation.mean()),
            "teinte_degres": hue_degres,
            "rouge_moyen": float(rgb_usable[:, 0].mean()),
            "vert_moyen": float(rgb_usable[:, 1].mean()),
            "bleu_moyen": float(rgb_usable[:, 2].mean()),
            "ratio_pixels_exploitables": ratio,
        })

    return pd.DataFrame(records)


def summarize(signatures):
    return signatures.groupby(
        ["jeu", "individu", "classe", "ordre", "angle_illumination"],
        as_index=False,
    ).agg({
        "luminosite_lineaire": "median",
        "saturation_moyenne": "median",
        "teinte_degres": "median",
        "rouge_moyen": "median",
        "vert_moyen": "median",
        "bleu_moyen": "median",
        "ratio_pixels_exploitables": "median",
    })


def create_plot(summary):
    train = summary[summary["jeu"] == "train"]
    test = summary[summary["jeu"] == "test"]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    metrics = [
        ("luminosite_lineaire", "Luminosité linéaire corrigée"),
        ("saturation_moyenne", "Saturation moyenne"),
        ("teinte_degres", "Teinte moyenne (degrés)"),
    ]

    for ax, (column, title) in zip(axes, metrics):
        for individu, group in train.groupby("individu"):
            ax.plot(
                group["angle_illumination"],
                group[column],
                marker="o",
                linewidth=2,
                label=f"Individu {individu}",
            )

        for individu, group in test.groupby("individu"):
            ax.plot(
                group["angle_illumination"],
                group[column],
                marker="o",
                linewidth=2,
                linestyle="--",
                label=f"Test {individu}",
            )

        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Angle d'éclairage (degrés)")
    axes[0].legend(ncol=3)
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT, dpi=180)
    print("Courbes :", OUTPUT_PLOT)


def main():
    signatures = load_signatures()
    summary = summarize(signatures)
    summary.to_csv(OUTPUT_CSV, index=False)
    print("Lignes individuelles par vue :", len(signatures))
    print("Signatures résumées :", len(summary))
    print("Fichier :", OUTPUT_CSV)
    create_plot(summary)


if __name__ == "__main__":
    main()
