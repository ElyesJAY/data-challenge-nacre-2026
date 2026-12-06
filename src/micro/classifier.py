"""Le classifieur micro : la recette, à un seul endroit.

Utilisé par evaluate.py (tests par lot caché) et, plus tard, par l'entraînement
du modèle final et l'application. Pour essayer un autre classifieur (SVM, kNN...),
il suffit de modifier make_classifier() : tout le reste s'adapte.

    fiche DINOv2 (768 nombres) ──► StandardScaler ──► LogisticRegression ──► % par catégorie
"""
import numpy as np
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


def exporter(clf) -> dict:
    """Classifieur entraîné -> simples tableaux numpy (portable : aucune dépendance à la version de scikit-learn)."""
    scaler, logreg = clf[0], clf[-1]
    return {"moyenne": scaler.mean_.astype(np.float64), "echelle": scaler.scale_.astype(np.float64),
            "poids": logreg.coef_.astype(np.float64), "constante": logreg.intercept_.astype(np.float64),
            "classes": np.asarray(logreg.classes_)}


def predire_probas(params: dict, X) -> np.ndarray:
    """Probabilités par catégorie (mêmes valeurs que predict_proba de scikit-learn).

    2 catégories : sigmoïde du score ; 3 et plus : softmax des scores.
    """
    Z = (np.asarray(X, dtype=np.float64) - params["moyenne"]) / params["echelle"]
    s = Z @ params["poids"].T + params["constante"]
    if s.shape[1] == 1:
        p1 = 1.0 / (1.0 + np.exp(-s[:, 0]))
        return np.column_stack([1.0 - p1, p1])
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)
