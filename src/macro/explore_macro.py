"""Phase 2 : exploration chiffrée des données macro (après cache_macro et masks_macro).

Figures produites dans results/figures/macro/ :
  explo_inventaire.png        images par individu x angle, plage de temps de pose, ouverture
  explo_balance_blancs.png    balance des blancs automatique (R/B) par image
  explo_linearite.png         test de linéarité : la correction /(t/N²) rend-elle 2 poses égales ?
  explo_couleurs_masque.png   distributions CIELAB (L*, a*, b*) DANS le masque de nacre
  explo_courbes_brutes.png    luminance nacre vs angle (aperçu ; signatures propres en Phase 4)

Exécution :  python -m src.macro.explore_macro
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
from src.macro.masks_macro import best_exposures, linearize  # noqa: E402

CACHE = config.CACHE_DIR / "macro"
FIG = config.RESULTS_DIR / "figures" / "macro"
COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 5: "#9467bd", 6: "#5a5a5a"}
LABELS = {1: "ind1 Bivalve · Ostreida", 2: "ind2 Bivalve · Anomia", 3: "ind3 Gast. · Monodonta",
          4: "ind4 Gast. · Calliostoma", 5: "ind5 Gast. · Haliotis", 6: "ind6 (jury)"}


def load():
    index = pd.read_csv(CACHE / "index_macro.csv")
    masks = {k: cv2.imread(str(CACHE / f"mask_ind{k}.png"), 0) > 0 for k in range(1, 7)}
    return index, masks


def fig_inventaire(index):
    full = index.copy()
    counts = pd.crosstab(full["individu"], full["angle_illumination"])
    ok = pd.crosstab(full[full["lisible"]]["individu"], full[full["lisible"]]["angle_illumination"])
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.imshow(ok.values, cmap="Blues", vmin=0, vmax=15)
    for i, ind in enumerate(ok.index):
        for j, ang in enumerate(ok.columns):
            g = full[(full["individu"] == ind) & (full["angle_illumination"] == ang) & full["lisible"]]
            txt = f"{ok.loc[ind, ang]}"
            if counts.loc[ind, ang] != ok.loc[ind, ang]:
                txt += f" (/{counts.loc[ind, ang]})"
            txt += f"\n1/{1 / g['t'].max():.0f}–1/{1 / g['t'].min():.0f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                    color="crimson" if counts.loc[ind, ang] != ok.loc[ind, ang] else "black")
    ap = full.groupby("individu")["ouverture"].agg(lambda s: "/".join(f"f{v:g}" for v in sorted(set(s))))
    ax.set_yticks(range(len(ok.index)), [f"{LABELS[i]}  [{ap[i]}]" for i in ok.index])
    ax.set_xticks(range(len(ok.columns)), [f"{a:.0f}°" for a in ok.columns])
    ax.set_title("Images lisibles par individu et angle (rouge : fichiers corrompus) — plage de temps de pose — [ouverture]")
    fig.tight_layout()
    fig.savefig(FIG / "explo_inventaire.png", dpi=110)
    plt.close(fig)


def fig_balance_blancs(index):
    d = index[index["lisible"]].copy()
    d["R/B"] = d["wb_r"] / d["wb_b"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for ind, g in d.groupby("individu"):
        jitter = (ind - 3.5) * 0.9
        ax.scatter(g["angle_illumination"] + jitter, g["R/B"], s=14, color=COLORS[ind], label=LABELS[ind], alpha=.8)
    ax.set_xlabel("angle d'illumination (°)")
    ax.set_ylabel("multiplicateur R / multiplicateur B")
    ax.set_title("Balance des blancs automatique (darktable « as shot ») : change à chaque image")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "explo_balance_blancs.png", dpi=110)
    plt.close(fig)
    return d.groupby("individu")["R/B"].describe()[["min", "50%", "max"]]


def fig_linearite(index, masks):
    """Paires de poses consécutives d'un même angle : rapport des radiances, par niveau 8 bits."""
    d = index[index["lisible"]]
    bins = np.arange(0, 256, 16)
    ratios = {b: [] for b in bins[:-1]}
    for (ind, _), g in d.groupby(["individu", "angle_illumination"]):
        g = g.sort_values("t")
        ims = [np.asarray(Image.open(p)) for p in g["cache_path"]]
        m = masks[ind]
        for i in range(len(ims) - 1):
            a, b = ims[i], ims[i + 1]                       # b = pose plus longue
            ea = g["t"].iloc[i] / g["ouverture"].iloc[i] ** 2
            eb = g["t"].iloc[i + 1] / g["ouverture"].iloc[i + 1] ** 2
            va, vb = a.max(2)[m], b.max(2)[m]
            ok = (va > 20) & (va < 250) & (vb < 254)
            ra = linearize(a).mean(2)[m][ok] / ea
            rb = linearize(b).mean(2)[m][ok] / eb
            lvl = vb[ok]
            r = rb / np.maximum(ra, 1e-9)
            for lo in bins[:-1]:
                sel = (lvl >= lo) & (lvl < lo + 16)
                if sel.sum() > 50:
                    ratios[lo].append(np.median(r[sel]))
    x = [lo + 8 for lo in bins[:-1] if ratios[lo]]
    med = [np.median(ratios[lo]) for lo in bins[:-1] if ratios[lo]]
    q1 = [np.percentile(ratios[lo], 25) for lo in bins[:-1] if ratios[lo]]
    q3 = [np.percentile(ratios[lo], 75) for lo in bins[:-1] if ratios[lo]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(x, q1, q3, alpha=.25, label="interquartile (paires)")
    ax.plot(x, med, "o-", label="médiane")
    ax.axhline(1, color="k", ls="--", lw=1, label="idéal (réponse linéaire)")
    ax.set_xlabel("niveau 8 bits du pixel dans la pose la plus longue")
    ax.set_ylabel("radiance(pose longue) / radiance(pose courte)")
    ax.set_title("Inverse sRGB + /(t/N²) : les deux poses ne concordent pas\n(courbe « filmic » de darktable, pixels de nacre uniquement)")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "explo_linearite.png", dpi=110)
    plt.close(fig)
    return pd.DataFrame({"niveau": x, "rapport_median": med})


def nacre_pixels(index, masks):
    """Pour chaque individu x angle : meilleure pose, radiance, Lab des pixels du masque."""
    out = []
    for ind in range(1, 7):
        best = best_exposures(index[index["lisible"]], ind)
        for _, r in best.iterrows():
            a = np.asarray(Image.open(r["cache_path"]))
            lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)[masks[ind]].astype(np.float32)
            lab[:, 0] *= 100 / 255
            lab[:, 1:] -= 128
            rad = linearize(a).mean(2)[masks[ind]] / (r["t"] / r["ouverture"] ** 2)
            out.append({"individu": ind, "angle": r["angle_illumination"], "lab": lab, "rad": rad,
                        "rad_cadre_entier": float((linearize(a).mean(2) / (r["t"] / r["ouverture"] ** 2)).mean())})
    return out


def fig_couleurs(px):
    fig, axes = plt.subplots(2, 6, figsize=(24, 8))
    for i, ind in enumerate(range(1, 7)):
        lab = np.concatenate([p["lab"] for p in px if p["individu"] == ind])
        sel = lab[np.random.default_rng(0).choice(len(lab), min(60000, len(lab)), replace=False)]
        ax = axes[0, i]
        ax.hexbin(sel[:, 1], sel[:, 2], gridsize=60, extent=(-30, 30, -30, 30), bins="log", cmap="magma")
        ax.axhline(0, color="w", lw=.5)
        ax.axvline(0, color="w", lw=.5)
        ax.set_title(f"{LABELS[ind]}\nchroma médiane C* = {np.median(np.hypot(sel[:, 1], sel[:, 2])):.1f}")
        ax.set_xlabel("a*  (vert ← → rouge)")
        ax.set_ylabel("b*  (bleu ← → jaune)")
        ax2 = axes[1, i]
        for p in [p for p in px if p["individu"] == ind]:
            c = np.hypot(p["lab"][:, 1], p["lab"][:, 2])
            ax2.hist(c, bins=60, range=(0, 40), histtype="step", density=True,
                     color=plt.cm.viridis(p["angle"] / 90), lw=1.2)
        ax2.set_xlabel("chroma C* (pixels du masque)")
        ax2.set_title("une courbe par angle (violet 0° → jaune 90°)")
    fig.suptitle("Couleur de la nacre DANS le masque (meilleure pose de chaque angle, CIELAB D65)", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "explo_couleurs_masque.png", dpi=75)
    plt.close(fig)


def fig_courbes(px):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    rows = []
    for ind in range(1, 7):
        sub = sorted([p for p in px if p["individu"] == ind], key=lambda p: p["angle"])
        ang = [p["angle"] for p in sub]
        nac = [np.median(p["rad"]) for p in sub]
        whole = [p["rad_cadre_entier"] for p in sub]
        ls = "--" if ind == 6 else "-"
        axes[0].plot(ang, whole, ls, marker="o", color=COLORS[ind], label=LABELS[ind])
        axes[1].plot(ang, np.array(nac) / np.max(nac), ls, marker="o", color=COLORS[ind], label=LABELS[ind])
        rows += [{"individu": ind, "angle": a, "radiance_mediane_nacre": n, "radiance_moyenne_cadre": w}
                 for a, n, w in zip(ang, nac, whole)]
    axes[0].set_title("AVANT : moyenne sur tout le cadre (fond inclus)")
    axes[0].set_yscale("log")
    axes[1].set_title("APRÈS : médiane dans le masque, normalisée par son max")
    for ax in axes:
        ax.set_xlabel("angle d'illumination (°)")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("radiance relative (sRGB⁻¹ / (t/N²))")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "explo_courbes_brutes.png", dpi=110)
    plt.close(fig)
    return pd.DataFrame(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    index, masks = load()
    fig_inventaire(index)
    print("Balance des blancs R/B par individu :\n", fig_balance_blancs(index).round(3))
    print("\nLinéarité (rapport médian par niveau) :\n", fig_linearite(index, masks).round(3).to_string(index=False))
    px = nacre_pixels(index, masks)
    fig_couleurs(px)
    curves = fig_courbes(px)
    curves.to_csv(CACHE / "explo_courbes_brutes.csv", index=False)
    lab_stats = []
    for ind in range(1, 7):
        lab = np.concatenate([p["lab"] for p in px if p["individu"] == ind])
        c = np.hypot(lab[:, 1], lab[:, 2])
        lab_stats.append({"individu": ind, "L_median": np.median(lab[:, 0]), "a_median": np.median(lab[:, 1]),
                          "b_median": np.median(lab[:, 2]), "C_median": np.median(c), "C_p90": np.percentile(c, 90)})
    print("\nCIELAB dans le masque :\n", pd.DataFrame(lab_stats).round(2).to_string(index=False))
    print("\nFigures :", FIG)


if __name__ == "__main__":
    main()
