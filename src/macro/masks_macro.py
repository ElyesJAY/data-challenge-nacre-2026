"""Étape 1 : un masque de nacre par individu (caméra fixe => valable pour tous les angles).

Principe (aucune étiquette taxonomique n'est utilisée) :
1. pour chaque angle, on prend l'exposition la mieux exposée (max de pixels 30..235) ;
2. radiance approximative = sRGB linéarisé / (t / N^2)  (ouverture prise en compte) ;
3. carte "max sur les angles" : la nacre, spéculaire, est très lumineuse à au moins un angle,
   le fond noir jamais ;
4. UN seuil global unique pour tous les individus (log10 radiance max > SEUIL_LOG) ;
5. cas du support plan beige d'ind4 (aussi lumineux que la coquille) : on ajuste
   automatiquement la droite de son bord et on exclut le demi-plan (+ marge) ;
6. nettoyage morphologique, suppression des petites composantes, érosion du bord.

Exécution :  python -m src.macro.masks_macro
Sorties   :  cache/macro/mask_ind{k}.png, results/figures/macro/masques_nacre.png,
             cache/macro/masks_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

CACHE = config.CACHE_DIR / "macro"
FIG_DIR = config.RESULTS_DIR / "figures" / "macro"

SEUIL_LOG = 1.2          # log10(radiance max) : unique, commun à tous les individus
MIN_COMPONENT = 0.002    # composantes < 0.2 % de l'image supprimées
EROSION_PX = 4           # on retire le liseré du bord (pixels mélangés nacre/fond)
SUPPORT_MARGE_PX = 12    # marge de sécurité autour du support plan
INDIVIDUS_AVEC_SUPPORT = {4}   # constaté visuellement (explore_macro), pas lié à la classe


def linearize(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32) / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def best_exposures(index: pd.DataFrame, individu: int) -> pd.DataFrame:
    """Pour chaque angle, l'image avec le plus de pixels bien exposés."""
    rows = []
    for _, group in index[index["individu"] == individu].groupby("angle_illumination"):
        scores = []
        for path in group["cache_path"]:
            m = np.asarray(Image.open(path)).max(axis=2)
            scores.append(((m > 30) & (m < 235)).mean())
        rows.append(group.iloc[int(np.argmax(scores))])
    return pd.DataFrame(rows)


def max_radiance(best: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    stack = []
    for _, r in best.iterrows():
        a = np.asarray(Image.open(r["cache_path"]))
        stack.append(linearize(a).mean(axis=2) / (r["t"] / r["ouverture"] ** 2))
    rad = np.stack(stack)
    return rad.max(axis=0), rad


def support_half_plane(bright: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Support plan touchant le bord gauche : bord droit x = a*y + b ajusté robustement."""
    h, w = bright.shape
    ys, xs = [], []
    for y in range(h):
        row = bright[y]
        if not row[0]:
            continue
        x = int(np.argmin(row)) if not row.all() else w   # 1re colonne sombre depuis la gauche
        ys.append(y)
        xs.append(x)
    ys, xs = np.array(ys, float), np.array(xs, float)
    # Ajustement robuste : on itère en retirant les lignes où la coquille prolonge la zone claire.
    keep = np.ones_like(ys, bool)
    for _ in range(5):
        a, b = np.polyfit(ys[keep], xs[keep], 1)
        resid = xs - (a * ys + b)
        keep = np.abs(resid) < max(3.0, 2.5 * np.median(np.abs(resid[keep])))
    yy, xx = np.mgrid[0:h, 0:w]
    support = xx <= a * yy + b + SUPPORT_MARGE_PX
    return support, (a, b)


def clean(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for lab in range(1, n):
        if stats[lab, cv2.CC_STAT_AREA] >= MIN_COMPONENT * m.size:
            keep[labels == lab] = 1
    if EROSION_PX:
        keep = cv2.erode(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EROSION_PX + 1,) * 2))
    return keep.astype(bool)


def main() -> None:
    index = pd.read_csv(CACHE / "index_macro.csv")
    index = index[index["lisible"]]
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 6, figsize=(24, 6.5))
    summary = []
    for i, individu in enumerate(range(1, 7)):
        best = best_exposures(index, individu)
        mx, _ = max_radiance(best)
        bright = np.log10(mx + 1e-6) > SEUIL_LOG
        support = np.zeros_like(bright)
        line = None
        if individu in INDIVIDUS_AVEC_SUPPORT:
            support, line = support_half_plane(bright)
        mask = clean(bright & ~support)
        cv2.imwrite(str(CACHE / f"mask_ind{individu}.png"), mask.astype(np.uint8) * 255)

        old_frame = bright.mean()  # moyenne sur tout le cadre, fond lumineux inclus (comparaison)
        summary.append({
            "individu": individu,
            "part_nacre_dans_cadre": float(mask.mean()),
            "part_support_exclu": float((support & bright).mean()),
            "part_fond_lumineux_hors_nacre": float((bright & ~mask).mean()),
            "droite_support": None if line is None else f"x = {line[0]:.3f}*y + {line[1]:.1f}",
        })

        view = np.asarray(Image.open(best[best["angle_illumination"] == 40].iloc[0]["cache_path"]))
        axes[0, i].imshow(view)
        axes[0, i].set_title(f"ind{individu} — 40°")
        overlay = view.copy()
        overlay[~mask] = (overlay[~mask] * 0.25).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        overlay = cv2.drawContours(overlay.copy(), contours, -1, (255, 255, 0), 2)
        axes[1, i].imshow(overlay)
        axes[1, i].set_title(f"masque : {mask.mean():.0%} du cadre")
        for ax in axes[:, i]:
            ax.axis("off")

    fig.suptitle(f"Masques de nacre — seuil global log10(radiance max) > {SEUIL_LOG}, "
                 "radiance = sRGB linéarisé / (t/N²)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "masques_nacre.png", dpi=80)
    df = pd.DataFrame(summary)
    df.to_csv(CACHE / "masks_summary.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
