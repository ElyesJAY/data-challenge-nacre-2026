"""Le classifieur micro : la recette, à un seul endroit.

Utilisé par evaluate.py (tests par lot caché) et, plus tard, par l'entraînement
du modèle final et l'application. Pour essayer un autre classifieur (SVM, kNN...),
il suffit de modifier make_classifier() : tout le reste s'adapte.

    fiche DINOv2 (768 nombres) ──► StandardScaler ──► LogisticRegression ──► % par catégorie
"""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_classifier():
    """Nouveau classifieur vierge (non entraîné).

    - StandardScaler     : met les nombres à la même échelle (appris sur l'entraînement seulement)
    - LogisticRegression : apprend un poids par nombre, renvoie des probabilités
        C=0.5                   prudence : limite l'apprentissage par cœur (peu de données)
        class_weight="balanced" : compense les catégories rares
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000),
    )
