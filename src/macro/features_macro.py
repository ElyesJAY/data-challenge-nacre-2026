"""Étape 4 : caractéristiques macro à partir des radiances fusionnées (HDR), DANS le masque de nacre.

Trois familles (aucune étiquette n'est utilisée ici) :
  A. Signature par angle      : luminance (ln Y), chromaticité CIE u'v' (saturation = distance au blanc,
                                teinte = angle autour du blanc, moyenne circulaire), part de pixels colorés.
  B. Descripteurs angulaires  : calculés PIXEL PAR PIXEL sur les 10 angles puis résumés
                                (angle du pic, contraste spéculaire max-médiane, déplacement de couleur).
                                Moins sensibles à la forme globale de l'échantillon que la courbe moyenne.
  C. Texture                  : LBP uniforme + GLCM sur ln Y (attention : échelle physique du pixel
                                inconnue et probablement différente entre individus).

Chaque individu est aussi découpé en 4 blocs spatiaux (k-means sur les coordonnées du masque).
Les blocs NE SONT PAS des individus indépendants : ils servent à mesurer la stabilité des
caractéristiques à l'intérieur d'une même coquille (bruit de mesure / hétérogénéité).

Exécution :  python -m src.macro.features_macro
Sorties   :  features/macro_signature_angle.csv  (individu x bloc x angle)
             features/macro_angulaire.csv         (individu x bloc)
             features/macro_texture.csv           (individu x bloc x angle)
             results/figures/macro/signature_iridescence.png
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
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

CACHE = config.CACHE_DIR / "macro"
HDR = CACHE / "hdr"
FIG = config.RESULTS_DIR / "figures" / "macro"
OUT = config.FEATURES_DIR
ANGLES = list(range(0, 100, 10))
N_BLOCS = 4
POIDS_MIN = 0.3                  # pixel fiable dans au moins une pose
SAT_COLORE = 0.02                # seuil u'v' "pixel nettement coloré" (~ couleur perceptible)
WHITE_UV = np.array([0.1978, 0.4683])  # D65
SRGB_TO_XYZ = np.array([[0.4124, 0.3576, 0.1805],
                        [0.2126, 0.7152, 0.0722],
                        [0.0193, 0.1192, 0.9505]])
COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 5: "#9467bd", 6: "#333333"}
LABELS = {1: "ind1 Bivalve · Ostreida", 2: "ind2 Bivalve · Anomia", 3: "ind3 Gast. · Monodonta",
          4: "ind4 Gast. · Calliostoma", 5: "ind5 Gast. · Haliotis", 6: "ind6 (jury, inconnu)"}


def to_luv(lnE: np.ndarray):
    """ln RGB linéaire -> (ln Y, u', v') — chromaticité indépendante de l'intensité."""
    rgb = np.exp(lnE.astype(np.float64))
    xyz = rgb @ SRGB_TO_XYZ.T
    X, Y, Z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    den = X + 15 * Y + 3 * Z + 1e-12
    return np.log(Y + 1e-12), 4 * X / den, 9 * Y / den


def load_individual(ind: int):
    mask = cv2.imread(str(CACHE / f"mask_ind{ind}.png"), 0) > 0
    data = {}
    for a in ANGLES:
        f = HDR / f"ind{ind}_a{a:02d}.npz"
        if f.exists():
            z = np.load(f)
            lnY, u, v = to_luv(z["lnE"])
            data[a] = dict(lnY=lnY, u=u, v=v, ok=mask & (z["poids"] > POIDS_MIN))
    return mask, data


def spatial_blocks(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    lab = KMeans(N_BLOCS, n_init=10, random_state=config.SEED).fit_predict(np.column_stack([xs, ys]))
    blocks = np.full(mask.shape, -1, int)
    blocks[ys, xs] = lab
    return blocks


def circ_mean_deg(angle_rad: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    if w.sum() <= 0:
        return np.nan, np.nan
    s, c = (np.sin(angle_rad) * w).sum() / w.sum(), (np.cos(angle_rad) * w).sum() / w.sum()
    return float(np.degrees(np.arctan2(s, c)) % 360), float(np.hypot(s, c))


def signature_features(d: dict, region: np.ndarray) -> dict:
    sel = d["ok"] & region
    if sel.sum() < 100:
        return {}
    lnY, du, dv = d["lnY"][sel], d["u"][sel] - WHITE_UV[0], d["v"][sel] - WHITE_UV[1]
    sat = np.hypot(du, dv)
    hue = np.arctan2(dv, du)
    h, r = circ_mean_deg(hue, sat)
    return {
        "lnY_med": float(np.median(lnY)),
        "lnY_iqr": float(np.subtract(*np.percentile(lnY, [75, 25]))),
        "lnY_p95": float(np.percentile(lnY, 95)),
        "sat_med": float(np.median(sat)),
        "sat_p90": float(np.percentile(sat, 90)),
        "frac_colore": float((sat > SAT_COLORE).mean()),
        "u_moy": float(np.average(d["u"][sel], weights=np.exp(lnY - lnY.max()))),
        "v_moy": float(np.average(d["v"][sel], weights=np.exp(lnY - lnY.max()))),
        "teinte_deg": h,
        "teinte_concentration": r,      # 1 = une seule teinte, 0 = teintes dispersées
        "n_pixels": int(sel.sum()),
    }


def angular_features(data: dict, region: np.ndarray) -> dict:
    """Pour chaque pixel : courbe sur les angles. On résume ensuite la distribution sur les pixels."""
    angs = sorted(data)
    lnY = np.stack([data[a]["lnY"] for a in angs])
    U = np.stack([data[a]["u"] for a in angs])
    V = np.stack([data[a]["v"] for a in angs])
    ok = np.stack([data[a]["ok"] for a in angs])
    sel = region & (ok.sum(0) >= len(angs) - 1)          # fiable à (presque) tous les angles
    if sel.sum() < 100:
        return {}
    Y, u, v, o = lnY[:, sel], U[:, sel], V[:, sel], ok[:, sel]
    Y = np.where(o, Y, np.nan)
    peak = np.array(angs)[np.nanargmax(Y, axis=0)]
    contrast = np.nanmax(Y, 0) - np.nanmedian(Y, 0)                  # ln(max/médiane) : spécularité
    width = (Y >= (np.nanmax(Y, 0) - np.log(2))[None]).sum(0) * 10.0  # largeur du lobe à mi-hauteur (°)
    u, v = np.where(o, u, np.nan), np.where(o, v, np.nan)
    travel = np.sqrt(np.nanvar(u, 0) + np.nanvar(v, 0))             # déplacement de couleur avec l'angle
    path = np.nansum(np.hypot(np.diff(u, axis=0), np.diff(v, axis=0)), 0)
    return {
        "pic_angle_moy": float(peak.mean()),
        "pic_angle_std": float(peak.std()),
        "pic_frac_0_20": float((peak <= 20).mean()),
        "pic_frac_30_60": float(((peak >= 30) & (peak <= 60)).mean()),
        "pic_frac_70_90": float((peak >= 70).mean()),
        "contraste_spec_med": float(np.median(contrast)),
        "contraste_spec_p90": float(np.percentile(contrast, 90)),
        "largeur_lobe_med": float(np.median(width)),
        "deplacement_couleur_med": float(np.median(travel)),
        "deplacement_couleur_p90": float(np.percentile(travel, 90)),
        "chemin_couleur_med": float(np.median(path)),
        "n_pixels": int(sel.sum()),
    }


def texture_features(d: dict, region: np.ndarray) -> dict:
    sel = d["ok"] & region
    if sel.sum() < 500:
        return {}
    img = d["lnY"].copy()
    lo, hi = np.percentile(img[sel], [1, 99])
    q = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    lbp = local_binary_pattern((q * 255).astype(np.uint8), P=8, R=2, method="uniform")
    inner = cv2.erode(sel.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hist = np.bincount(lbp[inner].astype(int), minlength=10)[:10].astype(float)
    hist /= max(hist.sum(), 1)
    # GLCM sur le plus grand rectangle de la boîte englobante, pixels hors masque = niveau 0 ignoré
    levels = 16
    g = (q * (levels - 2)).astype(np.uint8) + 1
    g[~inner] = 0
    ys, xs = np.nonzero(inner)
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    glcm = graycomatrix(g, distances=[2, 4], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=levels, symmetric=True, normed=False).astype(float)
    glcm[0, :] = 0
    glcm[:, 0] = 0
    glcm /= glcm.sum(axis=(0, 1), keepdims=True) + 1e-12
    out = {f"lbp_{k}": float(hist[k]) for k in range(10)}
    for prop in ["contrast", "homogeneity", "correlation", "energy"]:
        out[f"glcm_{prop}"] = float(graycoprops(glcm, prop).mean())
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    sig_rows, ang_rows, tex_rows = [], [], []
    peaks_for_plot = {}
    for ind in range(1, 7):
        mask, data = load_individual(ind)
        blocks = spatial_blocks(mask)
        regions = {"tout": mask, **{f"b{k}": blocks == k for k in range(N_BLOCS)}}
        for rname, region in regions.items():
            for a, d in data.items():
                f = signature_features(d, region)
                if f:
                    sig_rows.append({"individu": ind, "bloc": rname, "angle": a, **f})
                t = texture_features(d, region)
                if t:
                    tex_rows.append({"individu": ind, "bloc": rname, "angle": a, **t})
            g = angular_features(data, region)
            if g:
                ang_rows.append({"individu": ind, "bloc": rname, **g})
        # pour la figure : distribution des angles de pic (tout le masque)
        angs = sorted(data)
        lnY = np.stack([np.where(data[a]["ok"], data[a]["lnY"], np.nan) for a in angs])
        sel = mask & (np.isfinite(lnY).sum(0) >= len(angs) - 1)
        peaks_for_plot[ind] = np.array(angs)[np.nanargmax(lnY[:, sel], axis=0)]
        print(f"ind{ind} : caractéristiques calculées", flush=True)

    sig = pd.DataFrame(sig_rows)
    ang = pd.DataFrame(ang_rows)
    tex = pd.DataFrame(tex_rows)
    sig.to_csv(OUT / "macro_signature_angle.csv", index=False)
    ang.to_csv(OUT / "macro_angulaire.csv", index=False)
    tex.to_csv(OUT / "macro_texture.csv", index=False)

    plot_signature(sig, peaks_for_plot)
    pd.set_option("display.width", 220)
    print("\nDescripteurs angulaires (masque entier) :")
    print(ang[ang["bloc"] == "tout"].drop(columns=["bloc"]).round(3).to_string(index=False))
    print("\nSorties :", OUT)


def plot_signature(sig: pd.DataFrame, peaks: dict) -> None:
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 3)
    ax_l, ax_s, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    ax_f, ax_p = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1:])
    for ind in range(1, 7):
        s = sig[sig["individu"] == ind]
        whole = s[s["bloc"] == "tout"].sort_values("angle")
        blocks = s[s["bloc"] != "tout"]
        ls = "--" if ind == 6 else "-"
        kw = dict(color=COLORS[ind], ls=ls, marker="o", ms=4, lw=2)
        ref = whole["lnY_med"].max()
        for ax, col, transform in [(ax_l, "lnY_med", lambda x: np.exp(x - ref)),
                                   (ax_s, "sat_p90", lambda x: x),
                                   (ax_f, "frac_colore", lambda x: x)]:
            ax.plot(whole["angle"], transform(whole[col]), label=LABELS[ind], **kw)
            band = blocks.groupby("angle")[col].agg(["min", "max"]).reindex(whole["angle"])
            ax.fill_between(whole["angle"], transform(band["min"]), transform(band["max"]),
                            color=COLORS[ind], alpha=.12)
        ax_c.plot(whole["u_moy"], whole["v_moy"], color=COLORS[ind], ls=ls, lw=1.5)
        sc = ax_c.scatter(whole["u_moy"], whole["v_moy"], c=whole["angle"], cmap="viridis", s=28,
                          edgecolor=COLORS[ind], linewidth=1.2, zorder=3, vmin=0, vmax=90)
    ax_c.scatter(*WHITE_UV, marker="+", s=150, color="k", label="blanc D65")
    fig.colorbar(sc, ax=ax_c, label="angle (°)")
    ax_l.set_title("Luminance médiane (relative à son maximum)")
    ax_s.set_title("Saturation u'v' — 90ᵉ percentile (les pixels les plus irisés)")
    ax_f.set_title(f"Part des pixels nettement colorés (sat > {SAT_COLORE})")
    ax_c.set_title("Trajectoire de la couleur moyenne selon l'angle (u'v')")
    ax_c.set_xlabel("u'")
    ax_c.set_ylabel("v'")
    ax_c.legend(loc="lower right", fontsize=8)
    for ax in (ax_l, ax_s, ax_f):
        ax.set_xlabel("angle d'illumination (°)")
        ax.grid(alpha=.3)
    ax_l.legend(fontsize=8)
    # distribution des angles de pic, pixel par pixel
    bins = np.arange(-5, 100, 10)
    width = 1.4
    for k, ind in enumerate(range(1, 7)):
        h, _ = np.histogram(peaks[ind], bins=bins)
        ax_p.bar(np.arange(0, 100, 10) + (k - 2.5) * width, h / h.sum(), width=width,
                 color=COLORS[ind], label=LABELS[ind], hatch="//" if ind == 6 else None)
    ax_p.set_xticks(range(0, 100, 10))
    ax_p.set_xlabel("angle d'illumination où le pixel est le plus lumineux (°)")
    ax_p.set_ylabel("part des pixels de nacre")
    ax_p.set_title("Où se trouve le reflet ? Distribution PIXEL PAR PIXEL de l'angle du pic")
    ax_p.legend(fontsize=8, ncol=3)
    ax_p.grid(alpha=.3, axis="y")
    fig.suptitle("Signature d'iridescence — radiance calibrée, dans le masque de nacre "
                 "(bandes : min–max sur 4 blocs spatiaux du même individu)", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "signature_iridescence.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
