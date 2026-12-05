"""Approche E — COULEUR NORMALISÉE + PATCHES (candidat principal).

Combine les deux améliorations :
  1. normalisation « gray world » : retire la dominante d'éclairage du microscope,
     en gardant l'irisation (voir features_colornorm.py) ;
  2. 8 carrés de 224 px sans réduction : conserve la texture fine
     (voir features_patches.py).

    image ──► normalisation ──► 8 carrés ──► DINOv2 ──► moyenne ──► fiche (768)

    python -m src.micro.features_colornorm_patches
"""
from src.micro import features_colornorm, features_patches
from src.micro.dinov2_extractor import parse_model_arg, run


def prepare(img):
    return features_patches.prepare(features_colornorm.gray_world(img))   # (8, 3, 224, 224)


if __name__ == "__main__":
    run("colornorm_patches", prepare, parse_model_arg(__doc__))
