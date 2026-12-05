"""Approche C — NIVEAUX DE GRIS : test de dépendance à la couleur (diagnostic).

On retire toute la couleur. Ce n'est pas un candidat pour le modèle final :
cela sert à mesurer si le modèle s'appuie sur la couleur ou sur la structure.
  - score gris ≈ score couleur  -> le modèle s'appuie sur la structure
  - score gris << score couleur -> le modèle dépend de la couleur
                                   (vraie couleur de la nacre, ou éclairage ?)

    python -m src.micro.features_gray
"""
from src.micro.dinov2_extractor import parse_model_arg, resize_global, run, to_tensor


def prepare(img):
    gray = img.convert("L").convert("RGB")                  # 3 canaux identiques
    return to_tensor(resize_global(gray)).unsqueeze(0)


if __name__ == "__main__":
    run("gray", prepare, parse_model_arg(__doc__))
