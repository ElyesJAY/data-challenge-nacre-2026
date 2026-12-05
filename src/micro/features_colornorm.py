"""Approche D — COULEUR NORMALISÉE (« gray world ») : retirer la dominante d'éclairage.

Les couleurs varient fortement d'un lot à l'autre (rose, vert, jaune, gris),
en partie à cause de l'éclairage du microscope selon les séances.
On corrige la teinte générale de chaque image en ramenant la moyenne de
chaque canal (R, G, B) à la même valeur : la dominante disparaît, mais les
variations de couleur À L'INTÉRIEUR de l'image (irisation) sont conservées.

    python -m src.micro.features_colornorm
"""
import numpy as np
from PIL import Image

from src.micro.dinov2_extractor import parse_model_arg, resize_global, run, to_tensor


def gray_world(img: Image.Image) -> Image.Image:
    a = np.asarray(img, dtype=np.float32)
    channel_means = a.reshape(-1, 3).mean(0)                # moyenne R, G, B
    target = channel_means.mean()                           # gris moyen visé
    a = a * (target / np.maximum(channel_means, 1e-6))      # gain par canal
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def prepare(img):
    return to_tensor(resize_global(gray_world(img))).unsqueeze(0)


if __name__ == "__main__":
    run("colornorm", prepare, parse_model_arg(__doc__))
