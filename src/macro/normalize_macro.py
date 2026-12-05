from pathlib import Path
from fractions import Fraction

import cv2
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
PREPARED_CSV = PROJECT / "data" / "macro_prepared" / "prepare_macro.csv"
OUTPUT_CSV = PROJECT / "data" / "macro_normalized.csv"
AUDIT_CSV = PROJECT / "data" / "macro_normalized_audit.csv"
OUTPUT_DIR = PROJECT / "data" / "macro_normalized"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DARK_THRESHOLD = 8
SATURATION_THRESHOLD = 247
MIN_USABLE_RATIO = 0.30


def exposure_seconds(value):
    """Convertit une vitesse telle que 1/15 en 0.066666... seconde."""
    if pd.isna(value):
        return np.nan
    try:
        return float(Fraction(str(value).strip()))
    except (ValueError, ZeroDivisionError):
        return np.nan


def linearize_srgb(image):
    """Approximation sRGB -> luminance linéaire dans [0, 1]."""
    pixels = image.astype(np.float32) / 255.0
    linear = np.where(
        pixels <= 0.04045,
        pixels / 12.92,
        ((pixels + 0.055) / 1.055) ** 2.4,
    )
    return linear.astype(np.float32)


def usable_pixel_ratio(image):
    """Fraction des pixels ni noirs ni saturés."""
    gray = image.mean(axis=2)
    usable = (gray >= DARK_THRESHOLD) & (gray <= SATURATION_THRESHOLD)
    return float(usable.mean())


def mean_usable_radiance(image, exposure):
    """Couleur moyenne des pixels exploitables, corrigée par l'exposition."""
    linear = linearize_srgb(image)
    radiance = linear / exposure

    gray = image.mean(axis=2)
    usable = (gray >= DARK_THRESHOLD) & (gray <= SATURATION_THRESHOLD)
    pixels = radiance[usable]
    if pixels.size == 0:
        return np.nan

    return pixels.mean(axis=0)


def inspect_images(df):
    """Produit un rapport des pixels exploitables"""
    audit = []

    for _, row in df.iterrows():
        image_path = Path(str(row["prepared_path"]))
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            audit.append({
                **row.to_dict(),
                "temps_exposition_secondes": exposure_seconds(row["vitesse_obturation_(s)"]),
                "ratio_pixels_exploitables": np.nan,
                "statut": "image illisible",
            })
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ratio = usable_pixel_ratio(image)
        exposure = exposure_seconds(row["vitesse_obturation_(s)"])

        radiance = mean_usable_radiance(image, exposure) if np.isfinite(exposure) else np.nan
        if not np.isfinite(ratio):
            statut = "ratio invalide"
        elif ratio < MIN_USABLE_RATIO:
            statut = "rejetée — trop de noir/saturation"
        else:
            statut = "utilisable"

        audit.append({
            **row.to_dict(),
            "temps_exposition_secondes": exposure,
            "ratio_pixels_exploitables": ratio,
            "rayon_rouge_moyen": radiance[0] if isinstance(radiance, np.ndarray) else np.nan,
            "rayon_vert_moyen": radiance[1] if isinstance(radiance, np.ndarray) else np.nan,
            "rayon_bleu_moyen": radiance[2] if isinstance(radiance, np.ndarray) else np.nan,
            "statut": statut,
        })

    audit_df = pd.DataFrame(audit)
    audit_df.to_csv(AUDIT_CSV, index=False)

    train = audit_df[audit_df["jeu"] == "train"]
    print("Distribution du ratio sur les individus 1 à 5 :")
    print(train["ratio_pixels_exploitables"].describe().to_string())
    print("\nNombre d'images rejetées :", int((train["statut"] != "utilisable").sum()))
    print("Rapport d'audit :", AUDIT_CSV)

    return audit_df


def normalize_and_fuse(audit_df):
    """Fusionne les vues par individu/angle, séparément pour train et test."""
    records = []

    for (jeu, individu, angle), group in audit_df.groupby(["jeu", "individu", "angle_illumination"]):
        candidates = []

        for _, row in group.iterrows():
            if row["statut"] != "utilisable":
                continue

            image = cv2.imread(str(row["prepared_path"]), cv2.IMREAD_COLOR)
            if image is None:
                continue

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            exposure = exposure_seconds(row["vitesse_obturation_(s)"])

            if not np.isfinite(exposure) or exposure <= 0:
                continue

            gray = image.mean(axis=2)
            usable = (gray >= DARK_THRESHOLD) & (gray <= SATURATION_THRESHOLD)

            linear = linearize_srgb(image)
            radiance = linear / exposure

            radiance[~usable] = np.nan
            candidates.append(radiance)

        if not candidates:
            continue

        candidate_stack = np.stack(candidates, axis=0)
        fused = np.nanmedian(candidate_stack, axis=0)

        # Normalisation visuelle locale bornée uniquement pour sauvegarder une image JPEG.
        finite = fused[np.isfinite(fused)]
        if finite.size == 0:
            continue

        low = np.percentile(finite, 1)
        high = np.percentile(finite, 99)
        if high > low:
            visual = (fused - low) / (high - low)
        else:
            visual = np.nan_to_num(fused, nan=0.0)

        visual = np.clip(visual, 0.0, 1.0)
        visual = np.nan_to_num(visual, nan=0.0)
        fused_u8 = (visual * 255).astype(np.uint8)

        destination = OUTPUT_DIR / f"{jeu}_ind{int(individu)}_angle{int(angle):02d}.jpg"
        cv2.imwrite(str(destination), cv2.cvtColor(fused_u8, cv2.COLOR_RGB2BGR))

        records.append({
            "jeu": jeu,
            "individu": individu,
            "angle_illumination": angle,
            "nombre_images_utilisees": len(candidates),
            "chemin_fusionne": str(destination),
        })

    fusion_df = pd.DataFrame(records)
    fusion_df.to_csv(OUTPUT_CSV, index=False)
    print("\nFusions enregistrées :", len(fusion_df))
    print("Journal :", OUTPUT_CSV)


def create_preview():
    """Crée une grille des fusions disponibles."""
    fusion_df = pd.read_csv(OUTPUT_CSV)
    expected = fusion_df[fusion_df["jeu"] == "train"]

    tile_width, tile_height = 320, 240
    sheet = np.full((tile_height * 5, tile_width * 10, 3), 255, dtype=np.uint8)

    for _, row in expected.iterrows():
        individu = int(row["individu"])
        angle = int(row["angle_illumination"])
        image = cv2.imread(str(row["chemin_fusionne"]), cv2.IMREAD_COLOR)
        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (tile_width - 16, tile_height - 38))

        y = (individu - 1) * tile_height + 30
        x = (angle // 10) * tile_width + 8
        sheet[y:y + image.shape[0], x:x + image.shape[1]] = image

    preview_path = PROJECT / "data" / "macro_normalized_preview.jpg"
    cv2.imwrite(str(preview_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("Grille :", preview_path)


def main():
    df = pd.read_csv(PREPARED_CSV)
    audit_df = inspect_images(df)
    normalize_and_fuse(audit_df)
    create_preview()


if __name__ == "__main__":
    main()