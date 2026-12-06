"""Étape 2 : calibration radiométrique (courbe de réponse) — méthode de Debevec & Malik (1997).

Modèle physique (pipeline darktable : balance des blancs -> exposition -> filmic -> sRGB 8 bits) :
    Z_c = f_c( wb_c * E_c * t / N^2 )        pour chaque canal c
f_c est la MÊME pour toutes les images (paramètres exposition/filmic identiques sur toutes les images).
On estime g_c = ln f_c^-1 par moindres carrés pondérés, conjointement sur toutes les séries
(individu x angle) : pour un pixel p d'une série et une pose j :
    g_c(Z_pj) = ln E_p + ln(t_j / N_j^2) + ln wb_cj
Aucune étiquette taxonomique n'est utilisée.

Validation honnête : courbe ajustée sur la moitié des séries, cohérence mesurée sur l'autre moitié,
comparée à la méthode actuelle (inverse sRGB / t).

Exécution :  python -m src.macro.calibrate_macro
Sorties   :  cache/macro/response_curve.npy (3 x 256, ln E relatif), results/figures/macro/calibration_*.png,
             cache/macro/calibration_validation.csv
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
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.linalg import lsqr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

CACHE = config.CACHE_DIR / "macro"
FIG = config.RESULTS_DIR / "figures" / "macro"
ZMIN, ZMAX = 4, 251          # codes en dehors : bruit du noir / écrêtage
LAMBDA = 30.0                # lissage de la courbe
PIXELS_PAR_SERIE = 200
RNG = np.random.default_rng(config.SEED)


def hat(z: np.ndarray) -> np.ndarray:
    """Poids en chapeau : confiance maximale au milieu de la plage, nulle aux extrêmes."""
    z = np.asarray(z, float)
    w = np.minimum(z - ZMIN, ZMAX - z) / ((ZMAX - ZMIN) / 2)
    return np.clip(w, 0, 1)


def srgb_inverse_log() -> np.ndarray:
    z = np.arange(256) / 255.0
    lin = np.where(z <= 0.04045, z / 12.92, ((z + 0.055) / 1.055) ** 2.4)
    return np.log(np.maximum(lin, 1e-6))


def load_series(use_wb: bool = True, jeu: str = "train") -> list[dict]:
    """Séries multi-poses. Par défaut UNIQUEMENT les individus d'entraînement (ind1-5) :
    l'individu du jury (ind6) ne doit servir à ajuster aucun paramètre, même sans étiquette."""
    index = pd.read_csv(CACHE / "index_macro.csv")
    index = index[index["lisible"] & (index["jeu"] == jeu)]
    series = []
    for (ind, ang), g in index.groupby(["individu", "angle_illumination"]):
        if len(g) < 2:
            continue
        g = g.sort_values("t")
        mask = cv2.imread(str(CACHE / f"mask_ind{ind}.png"), 0) > 0
        imgs = np.stack([np.asarray(Image.open(p))[mask] for p in g["cache_path"]])   # (J, P, 3)
        log_exp = np.log(g["t"].values / g["ouverture"].values ** 2)                   # (J,)
        wb = np.stack([g["wb_r"], g["wb_g"], g["wb_b"]], axis=1).astype(float)          # (J, 3)
        log_wb = np.log(wb) if use_wb else np.zeros_like(wb)
        series.append(dict(individu=ind, angle=ang, imgs=imgs, log_exp=log_exp, log_wb=log_wb,
                           noms=g["nom_image"].tolist(), ouvertures=g["ouverture"].values))
    return series


def sample_pixels(s: dict, n: int) -> np.ndarray:
    """Pixels répartis sur toute la gamme de luminosité de la pose médiane."""
    mid = s["imgs"][len(s["imgs"]) // 2].mean(axis=1)
    order = np.argsort(mid)
    picks = np.linspace(0, len(order) - 1, n).astype(int)
    return order[picks]


def solve_debevec(series: list[dict], channel: int) -> np.ndarray:
    rows, cols, vals, rhs = [], [], [], []
    eq = 0
    n_pix_total = 0
    samples = [sample_pixels(s, PIXELS_PAR_SERIE) for s in series]
    for s, pix in zip(series, samples):
        Z = s["imgs"][:, pix, channel].astype(int)          # (J, n)
        off = (s["log_exp"] + s["log_wb"][:, channel])[:, None] * np.ones_like(Z)
        pid = 256 + n_pix_total + np.arange(Z.shape[1])[None, :] * np.ones_like(Z)
        W = hat(Z)
        keep = W > 0
        z, w, o, p = Z[keep], W[keep], off[keep], pid[keep]
        ids = eq + np.arange(len(z))
        rows += list(np.repeat(ids, 2))
        cols += list(np.column_stack([z, p]).ravel())
        vals += list(np.column_stack([w, -w]).ravel())
        rhs += list(w * o)
        eq += len(z)
        n_pix_total += Z.shape[1]
    # ancrage : g(128) = 0
    rows.append(eq); cols.append(128); vals.append(1.0); rhs.append(0.0); eq += 1
    # lissage
    for z in range(1, 255):
        w = LAMBDA * max(hat(z), 0.05)
        rows += [eq, eq, eq]
        cols += [z - 1, z, z + 1]
        vals += [w, -2 * w, w]
        rhs.append(0.0)
        eq += 1
    A = coo_matrix((vals, (rows, cols)), shape=(eq, 256 + n_pix_total)).tocsr()
    x = lsqr(A, np.array(rhs), atol=1e-10, btol=1e-10, iter_lim=20000)[0]
    g = x[:256]
    # les codes extrêmes sont peu contraints : extrapolation linéaire + monotonie stricte
    lo, hi = ZMIN + 2, ZMAX - 2
    g[:lo] = g[lo] + (np.arange(lo) - lo) * (g[lo + 4] - g[lo]) / 4
    g[hi + 1:] = g[hi] + (np.arange(hi + 1, 256) - hi) * (g[hi] - g[hi - 4]) / 4
    return np.maximum.accumulate(g + 1e-9 * np.arange(256))


def radiance(s: dict, curves: np.ndarray, j: int, use_wb: bool = True) -> np.ndarray:
    """ln E par pixel et canal pour la pose j (NaN si code hors plage fiable)."""
    Z = s["imgs"][j].astype(int)
    lnE = np.stack([curves[c][Z[:, c]] for c in range(3)], axis=1) - s["log_exp"][j]
    if use_wb:
        lnE = lnE - s["log_wb"][j][None, :]
    bad = (Z <= ZMIN + 6) | (Z >= ZMAX - 2)
    lnE[bad.any(axis=1)] = np.nan
    return lnE


def consistency(series: list[dict], curves: np.ndarray, use_wb: bool) -> pd.DataFrame:
    """Écart entre poses consécutives d'une même série, pixels valides dans les deux."""
    out = []
    for s in series:
        for j in range(len(s["imgs"]) - 1):
            a, b = radiance(s, curves, j, use_wb), radiance(s, curves, j + 1, use_wb)
            ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
            if ok.sum() < 200:
                continue
            lum = (b[ok].mean(1) - a[ok].mean(1))                      # ln rapport de luminance
            chroma = (b[ok] - b[ok].mean(1, keepdims=True)) - (a[ok] - a[ok].mean(1, keepdims=True))
            out.append(dict(individu=s["individu"], angle=s["angle"],
                            biais_lum=float(np.median(lum)),
                            ecart_lum=float(np.median(np.abs(lum))),
                            ecart_chroma=float(np.median(np.abs(chroma[:, [0, 2]]))),
                            delta_wb=float(abs(np.diff(s["log_wb"][j:j + 2, 0] - s["log_wb"][j:j + 2, 2])[0]))))
    return pd.DataFrame(out)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    series = load_series(use_wb=True)
    print(f"Séries multi-poses : {len(series)}")

    # Validation croisée : 2 moitiés de séries (tirage fixe), ajustement sur l'une, test sur l'autre.
    perm = RNG.permutation(len(series))
    halves = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
    base = np.stack([srgb_inverse_log()] * 3)
    rows = []
    for h, (fit_idx, test_idx) in enumerate([(halves[0], halves[1]), (halves[1], halves[0])]):
        fit = [series[i] for i in fit_idx]
        test = [series[i] for i in test_idx]
        curves = np.stack([solve_debevec(fit, c) for c in range(3)])
        for name, cv, wb in [("inverse sRGB / t (actuel)", base, False),
                             ("inverse sRGB / (t/N²) + WB", base, True),
                             ("Debevec sans WB", curves, False),
                             ("Debevec + t/N² + WB", curves, True)]:
            r = consistency(test, cv, wb)
            rows.append(dict(moitie=h, methode=name, biais_lum_median=r["biais_lum"].median(),
                             ecart_lum_median=r["ecart_lum"].median(),
                             ecart_lum_p90=r["ecart_lum"].quantile(.9),
                             ecart_chroma_median=r["ecart_chroma"].median()))
    val = pd.DataFrame(rows)
    summary = val.groupby("methode", sort=False)[["biais_lum_median", "ecart_lum_median", "ecart_lum_p90",
                                                   "ecart_chroma_median"]].mean()
    summary.to_csv(CACHE / "calibration_validation.csv")
    print("\nCohérence entre 2 poses consécutives (séries NON utilisées pour l'ajustement)")
    print("valeurs en ln : 0.10 ≈ 10 % d'écart ; idéal = 0")
    print(summary.round(4).to_string())

    # Courbe finale : ajustée sur toutes les séries d'ENTRAÎNEMENT (ind1-5).
    curves = np.stack([solve_debevec(series, c) for c in range(3)])
    np.save(CACHE / "response_curve.npy", curves)

    # Contrôle sur l'individu du jury, jamais vu par l'ajustement (évaluation seulement).
    test_series = load_series(use_wb=True, jeu="test")
    rt = consistency(test_series, curves, True)
    r0 = consistency(test_series, base, False)
    print(f"\nContrôle sur ind6 (non utilisé pour l'ajustement) : écart médian "
          f"{r0['ecart_lum'].median():.4f} (inverse sRGB / t) -> {rt['ecart_lum'].median():.4f} (Debevec), "
          f"biais {r0['biais_lum'].median():+.4f} -> {rt['biais_lum'].median():+.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for c, col in enumerate("rgb"):
        axes[0].plot(curves[c], np.arange(256), color=col, label=f"Debevec canal {col.upper()}")
    axes[0].plot(base[0] - base[0][128], np.arange(256), "k--", label="inverse sRGB (hypothèse actuelle)")
    axes[0].set_xlabel("ln exposition relative")
    axes[0].set_ylabel("code 8 bits")
    axes[0].set_title("Courbe de réponse estimée (darktable filmic) vs gamma sRGB")
    axes[0].legend()
    axes[0].grid(alpha=.3)
    m = val.groupby("methode", sort=False)["ecart_lum_median"].mean()
    axes[1].barh(m.index, m.values * 100, color=["#bbb", "#999", "#79c", "#27a"])
    axes[1].set_xlabel("écart médian de luminance entre 2 poses (%) — séries de test")
    axes[1].set_title("Validation croisée (2 moitiés des séries)")
    axes[1].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "calibration_courbe.png", dpi=110)
    plt.close(fig)
    print("\nCourbe :", CACHE / "response_curve.npy")


if __name__ == "__main__":
    main()
