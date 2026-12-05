"""Approche A — GLOBAL : l'image entière, réduite, vue en une fois par DINOv2.

Vue d'ensemble de la zone (grands motifs : anneaux, lignes de croissance).
C'est l'approche de référence.

    python -m src.micro.features_global
    python -m src.micro.features_global --model dinov2_vitb14
"""
from src.micro.dinov2_extractor import parse_model_arg, resize_global, run, to_tensor


def prepare(img):
    return to_tensor(resize_global(img)).unsqueeze(0)       # (1, 3, 280, 518)


if __name__ == "__main__":
    run("global", prepare, parse_model_arg(__doc__))
