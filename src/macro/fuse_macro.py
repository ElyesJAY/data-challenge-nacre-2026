"""Étape 3 : fusion HDR des poses de chaque angle -> 1 carte de radiance par individu x angle.

Pour chaque pose : ln E = g(Z) - ln(t/N²) - ln(wb)   (g = courbe Debevec de calibrate_macro).
Fusion = moyenne pondérée par le poids "chapeau" (pixels trop sombres / trop clairs : poids ~0).

Contrôle de cohérence automatique (même règle pour toutes les séries, aucun choix manuel) :
une pose dont la radiance médiane (dans le masque) s'écarte de plus de SEUIL_INCOHERENCE de la
médiane de la série est exclue (ex. : changement d'éclairage en cours de série).

Exécution :  python -m src.macro.fuse_macro
Sorties   :  cache/macro/hdr/ind{k}_a{angle:02d}.npz (lnE float32 HxWx3, poids), cache/macro/fusion_journal.csv,
             cache/macro/fusion_exclusions.csv, results/figures/macro/fusion_*.png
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
from src.macro.calibrate_macro import ZMAX, ZMIN, hat, srgb_inverse_log  # noqa: E402

CACHE = config.CACHE_DIR / "macro"
HDR = CACHE / "hdr"
FIG = config.RESULTS_DIR / "figures" / "macro"
SEUIL_INCOHERENCE = 0.25   # en ln (~28 %) ; l'erreur résiduelle normale entre 2 poses est ~4 %


WB_REF = None  # balance des blancs de référence UNIQUE (médiane de toutes les images), fixée dans main()


def ln_radiance(img: np.ndarray, row: pd.Series, curves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ln E : on annule la balance des blancs propre à l'image puis on applique la référence commune.

    La référence est une constante identique pour toutes les images : elle ne change aucune
    comparaison, elle évite seulement la dominante verte de l'espace natif du capteur.
    """
    Z = img.astype(int)
    lnE = np.stack([curves[c][Z[..., c]] for c in range(3)], axis=-1)
    lnE -= np.log(row["t"] / row["ouverture"] ** 2)
    lnE -= np.log(np.array([row["wb_r"], row["wb_g"], row["wb_b"]], float) / WB_REF)[None, None, :]
    w = hat(Z).min(axis=-1)          # le canal le moins fiable décide
    return lnE.astype(np.float32), w.astype(np.float32)


def fuse_series(g: pd.DataFrame, mask: np.ndarray, curves: np.ndarray):
    imgs = [np.asarray(Image.open(p)) for p in g["cache_path"]]
    lnEs, ws = zip(*[ln_radiance(im, r, curves) for im, (_, r) in zip(imgs, g.iterrows())])
    lnEs, ws = np.stack(lnEs), np.stack(ws)                         # (J,H,W,3), (J,H,W)

    # Contrôle de cohérence : écart de chaque pose à la médiane pixel par pixel de la série.
    lum = lnEs.mean(-1)
    valid = ws > 0.1
    ref = np.nanmedian(np.where(valid, lum, np.nan), axis=0)
    devs = []
    for j in range(len(imgs)):
        sel = valid[j] & mask & np.isfinite(ref)
        devs.append(float(np.median(lum[j][sel] - ref[sel])) if sel.sum() > 200 else np.nan)
    devs = np.array(devs)
    keep = ~(np.abs(devs) > SEUIL_INCOHERENCE)
    if keep.sum() == 0:
        keep[:] = True

    W = ws[keep]
    num = (W[..., None] * lnEs[keep]).sum(0)
    den = W.sum(0)
    fused = num / np.maximum(den, 1e-6)[..., None]
    # Pixels sans aucune pose fiable : on prend la pose la plus proche de la plage utile.
    none = den <= 1e-6
    if none.any():
        lnk = lnEs[keep]
        Zmean = np.stack([im.mean(-1) for im, k in zip(imgs, keep) if k])
        best = np.argmin(np.abs(Zmean - 128), axis=0)
        fallback = np.take_along_axis(lnk, best[None, ..., None].repeat(3, -1), 0)[0]
        fused[none] = fallback[none]
    return fused.astype(np.float32), den.astype(np.float32), devs, keep, lnEs, ws, imgs


def main() -> None:
    HDR.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    curves = np.load(CACHE / "response_curve.npy")
    base = np.stack([srgb_inverse_log()] * 3)
    index = pd.read_csv(CACHE / "index_macro.csv")
    index = index[index["lisible"]]
    global WB_REF
    # Référence calculée sur les images d'ENTRAÎNEMENT uniquement (ind6 ne fixe aucun paramètre).
    WB_REF = index[index["jeu"] == "train"][["wb_r", "wb_g", "wb_b"]].median().values.astype(float)
    print("Balance des blancs de référence (médiane globale R, G, B) :", WB_REF.round(3))

    journal, exclusions, pairs_before, pairs_after = [], [], [], []
    rng = np.random.default_rng(config.SEED)
    for (ind, ang), g in index.groupby(["individu", "angle_illumination"]):
        g = g.sort_values("t")
        mask = cv2.imread(str(CACHE / f"mask_ind{ind}.png"), 0) > 0
        fused, wsum, devs, keep, lnEs, ws, imgs = fuse_series(g, mask, curves)
        np.savez(HDR / f"ind{ind}_a{int(ang):02d}.npz", lnE=fused, poids=wsum)

        for (_, r), d, k in zip(g.iterrows(), devs, keep):
            if not k:
                exclusions.append(dict(individu=ind, angle=ang, nom_image=r["nom_image"],
                                       pose=r["vitesse_obturation_(s)"], ouverture=r["ouverture"],
                                       ecart_ln=round(d, 3)))
        valid_mask = (wsum > 0.1) & mask
        journal.append(dict(individu=ind, angle=ang, poses=len(g), poses_gardees=int(keep.sum()),
                            part_masque_fiable=float(valid_mask.sum() / mask.sum()),
                            ln_radiance_mediane=float(np.median(fused.mean(-1)[mask]))))

        # Échantillons pour la figure "pose j vs pose j+1" (avant / après calibration)
        for j in range(len(imgs) - 1):
            if not (keep[j] and keep[j + 1]):
                continue
            sel = mask & (ws[j] > 0.2) & (ws[j + 1] > 0.2)
            idx = np.flatnonzero(sel)
            if idx.size < 50:
                continue
            idx = rng.choice(idx, min(300, idx.size), replace=False)
            a = lnEs[j].mean(-1).ravel()[idx]
            b = lnEs[j + 1].mean(-1).ravel()[idx]
            pairs_after.append(np.column_stack([a, b]))
            # même chose avec l'hypothèse sRGB (sans ouverture ni balance des blancs), pour comparaison
            r0, r1 = g.iloc[j], g.iloc[j + 1]
            za, zb = imgs[j].reshape(-1, 3)[idx].astype(int), imgs[j + 1].reshape(-1, 3)[idx].astype(int)
            a0 = np.log(np.exp(base[0][za]).mean(1)) - np.log(r0["t"])
            b0 = np.log(np.exp(base[0][zb]).mean(1)) - np.log(r1["t"])
            pairs_before.append(np.column_stack([a0, b0]))
        print(f"ind{ind} {ang:>4.0f}° : {keep.sum()}/{len(g)} poses gardées", flush=True)

    jr = pd.DataFrame(journal)
    jr.to_csv(CACHE / "fusion_journal.csv", index=False)
    ex = pd.DataFrame(exclusions)
    ex.to_csv(CACHE / "fusion_exclusions.csv", index=False)
    print("\nPoses exclues par le contrôle de cohérence :")
    print(ex.to_string(index=False) if len(ex) else "aucune")

    # Figure de validation : pose j vs pose j+1
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, data, title in [(axes[0], np.vstack(pairs_before), "AVANT : inverse sRGB / t"),
                            (axes[1], np.vstack(pairs_after), "APRÈS : Debevec + t/N² + balance des blancs")]:
        x, y = data[:, 0] - np.median(data[:, 0]), data[:, 1] - np.median(data[:, 0])
        ax.hexbin(x, y, gridsize=80, bins="log", cmap="viridis", extent=(-4, 4, -4, 4))
        ax.plot([-4, 4], [-4, 4], "r--", lw=1.2, label="y = x (idéal)")
        d = y - x
        ax.set_title(f"{title}\nécart médian |Δ| = {np.median(np.abs(d)) * 100:.1f} %, biais = {np.median(d) * 100:+.1f} %")
        ax.set_xlabel("ln radiance — pose courte")
        ax.set_ylabel("ln radiance — pose suivante (plus longue)")
        ax.legend(loc="upper left")
    fig.suptitle("Deux poses du même angle doivent donner la même radiance (pixels de nacre, toutes séries)")
    fig.tight_layout()
    fig.savefig(FIG / "fusion_validation_poses.png", dpi=110)
    plt.close(fig)

    # Grille des images fusionnées : même échelle d'affichage pour tous les angles d'un individu
    fig, axes = plt.subplots(6, 10, figsize=(30, 13))
    for i, ind in enumerate(range(1, 7)):
        mask = cv2.imread(str(CACHE / f"mask_ind{ind}.png"), 0) > 0
        maps = {int(a): np.load(HDR / f"ind{ind}_a{int(a):02d}.npz")["lnE"]
                for a in jr[jr["individu"] == ind]["angle"]}
        allv = np.concatenate([m.mean(-1)[mask] for m in maps.values()])
        lo, hi = np.percentile(allv, 1), np.percentile(allv, 99.5)
        for j, a in enumerate(range(0, 100, 10)):
            ax = axes[i, j]
            ax.axis("off")
            if a not in maps:
                continue
            E = np.exp(maps[a] - hi)                     # échelle commune par individu
            disp = np.clip(E / np.exp(0), 0, 1) ** (1 / 2.2)
            ax.imshow(disp)
            ax.set_title(f"ind{ind} {a}°", fontsize=9)
    fig.suptitle("Radiance fusionnée (HDR) — échelle d'affichage COMMUNE à tous les angles d'un individu", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIG / "fusion_grille.png", dpi=55)
    plt.close(fig)
    print("\nJournal :", CACHE / "fusion_journal.csv")


if __name__ == "__main__":
    main()
