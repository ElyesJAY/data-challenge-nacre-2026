"""Approche B — PATCHES : 8 carrés de 224 px pris dans l'image, sans réduction.

Chaque carré est vu à meilleure résolution que dans l'approche globale :
on conserve davantage de texture fine (tablettes, grain). Les 8 vecteurs
sont moyennés en un seul.

    ┌────┬────┬────┬────┐
    │ 1  │ 2  │ 3  │ 4  │   grille 4 x 2 répartie sur l'image (1024 x ~560)
    ├────┼────┼────┼────┤
    │ 5  │ 6  │ 7  │ 8  │
    └────┴────┴────┴────┘

    python -m src.micro.features_patches
"""
import numpy as np
import torch

from src.micro.dinov2_extractor import parse_model_arg, run, to_tensor

TILE, N_COLS, N_ROWS = 224, 4, 2


def prepare(img):
    w, h = img.size
    xs = np.linspace(0, w - TILE, N_COLS).astype(int)
    ys = np.linspace(0, h - TILE, N_ROWS).astype(int)
    tiles = [to_tensor(img.crop((x, y, x + TILE, y + TILE))) for y in ys for x in xs]
    return torch.stack(tiles)                                # (8, 3, 224, 224)


if __name__ == "__main__":
    run("patches", prepare, parse_model_arg(__doc__))
