"""Prépare les visuels macro du dashboard à partir des radiances HDR calibrées (lecture seule).

Aucun paramètre n'est appris ici : simple mise en forme pour l'affichage.
  - une vignette par individu x angle, tone-mapping COMMUN à tous les angles d'un individu
    (on voit donc la vraie variation de luminosité et de couleur avec l'angle) ;
  - la carte « angle du pic » : pour chaque pixel de nacre, l'angle d'éclairage où il est le plus lumineux.

Sorties (locales : images dérivées des données confidentielles)
  cache/dashboard/macro/ind{k}_a{angle}.png
  cache/dashboard/macro/pic_ind{k}.npz        (angle du pic, masque ; résolution / 2)

    python -m src.common.dashboard_macro
"""
from __future__ import annotations

import cv2
import numpy as np

import config

HDR = config.CACHE_DIR / "macro" / "hdr"
OUT = config.CACHE_DIR / "dashboard" / "macro"
ANGLES = list(range(0, 100, 10))
LARGEUR = 640


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ind in range(1, 7):
        mask = cv2.imread(str(config.CACHE_DIR / "macro" / f"mask_ind{ind}.png"), 0)
        if mask is None:
            continue
        mask = mask > 0
        lnE = {}
        for a in ANGLES:
            f = HDR / f"ind{ind}_a{a:02d}.npz"
            if f.exists():
                lnE[a] = np.load(f)["lnE"].astype(np.float32)
        if not lnE:
            continue
        # échelle commune : 99,5e centile de la luminance dans le masque, sur tous les angles
        lum = np.concatenate([e[mask].mean(1) for e in lnE.values()])
        top = np.percentile(lum[np.isfinite(lum)], 99.5)
        for a, e in lnE.items():
            rgb = np.exp(np.nan_to_num(e, nan=-20.0) - top)
            img = np.clip(rgb, 0, 1) ** (1 / 2.2)
            img = (img * 255).astype(np.uint8)
            h = round(img.shape[0] * LARGEUR / img.shape[1])
            small = cv2.resize(img, (LARGEUR, h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT / f"ind{ind}_a{a:02d}.png"), cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        # angle du pic, pixel par pixel
        angs = sorted(lnE)
        Y = np.stack([np.nan_to_num(lnE[a].mean(2), nan=-20.0) for a in angs])
        pic = np.array(angs, float)[Y.argmax(0)]
        pic[~mask] = np.nan
        pic_s = pic[::2, ::2]
        np.savez_compressed(OUT / f"pic_ind{ind}.npz", pic=pic_s.astype(np.float32), mask=mask[::2, ::2])
        print(f"ind{ind} : {len(lnE)} angles, vignettes et carte du pic écrites")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
