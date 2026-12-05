"""Étape 4b : embeddings DINOv2 (ViT-S/14, gelé) sur des IMAGETTES prises DANS le masque de nacre.

Différences avec l'ancien extract_dinov2.py (supprimé ; image entière 512x512 déformée, fond inclus) :
- source = radiance fusionnée (HDR calibrée), tone-mapping identique pour toutes les images
  (normalisation par le 99e percentile du masque, gamma 1/2.2) ;
- imagettes 64x64 px (cache 1036x690) couvrant >= 60 % de nacre, redimensionnées en 224 ;
- au plus MAX_PATCHES imagettes par individu x angle (tirage fixe) pour équilibrer les individus.
Chaque imagette garde (individu, angle, bloc spatial) : on n'agrège PAS ici, pour pouvoir
moyenner proprement au niveau individu dans la validation (Phase 5).

Exécution :  python -m src.macro.features_dinov2_macro      (~2-4 min sur CPU)
Sortie    :  features/macro_dinov2_patches.npz  (X: n x 384, meta: individu, angle, bloc, y, x)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.macro.features_macro import ANGLES, N_BLOCS, spatial_blocks  # noqa: E402

CACHE = config.CACHE_DIR / "macro"
HDR = CACHE / "hdr"
MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
PATCH, STRIDE, COVERAGE, MAX_PATCHES = 64, 32, 0.60, 30   # 64 px : seule taille qui donne des imagettes pour ind4
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def tone_map(lnE: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lum = lnE.mean(-1)
    ref = np.percentile(lum[mask], 99)
    return np.clip(np.exp(lnE - ref), 0, 1) ** (1 / 2.2)


def main() -> None:
    torch.manual_seed(config.SEED)
    rng = np.random.default_rng(config.SEED)
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0, img_size=224).eval()
    feats, meta = [], []
    for ind in range(1, 7):
        mask = cv2.imread(str(CACHE / f"mask_ind{ind}.png"), 0) > 0
        blocks = spatial_blocks(mask)
        # positions d'imagettes valides (identiques pour tous les angles : caméra fixe)
        cov = cv2.boxFilter(mask.astype(np.float32), -1, (PATCH, PATCH), normalize=True,
                            borderType=cv2.BORDER_CONSTANT)
        pos = [(y, x) for y in range(0, mask.shape[0] - PATCH + 1, STRIDE)
               for x in range(0, mask.shape[1] - PATCH + 1, STRIDE)
               if cov[y + PATCH // 2, x + PATCH // 2] >= COVERAGE]
        if len(pos) > MAX_PATCHES:
            pos = [pos[i] for i in sorted(rng.choice(len(pos), MAX_PATCHES, replace=False))]
        print(f"ind{ind} : {len(pos)} imagettes par angle", flush=True)
        for a in ANGLES:
            f = HDR / f"ind{ind}_a{a:02d}.npz"
            if not f.exists() or not pos:
                continue
            img = tone_map(np.load(f)["lnE"], mask)
            batch = []
            for (y, x) in pos:
                p = img[y:y + PATCH, x:x + PATCH] * mask[y:y + PATCH, x:x + PATCH, None]
                p = cv2.resize(p.astype(np.float32), (224, 224), interpolation=cv2.INTER_CUBIC)
                batch.append(((p - MEAN) / STD).transpose(2, 0, 1))
                b = blocks[y:y + PATCH, x:x + PATCH]
                b = b[b >= 0]
                meta.append(dict(individu=ind, angle=a, bloc=f"b{np.bincount(b, minlength=N_BLOCS).argmax()}",
                                 y=y, x=x))
            with torch.inference_mode():
                feats.append(model(torch.from_numpy(np.stack(batch))).numpy())
    X = np.vstack(feats).astype(np.float32)
    meta = pd.DataFrame(meta)
    out = config.FEATURES_DIR / "macro_dinov2_patches.npz"
    np.savez(out, X=X, **{c: meta[c].values for c in meta.columns})
    print("Embeddings :", X.shape, "->", out)
    print(meta.groupby("individu").size().to_string())


if __name__ == "__main__":
    main()
