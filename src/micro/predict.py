"""Étape 7b — Prédictions du modèle final micro (jeu jury), réutilisable par l'app.

Pour chaque coquillage :
  1. chaque image passe dans les classifieurs de chaque niveau ;
  2. vote : moyenne des probabilités de toutes ses images ;
  3. descente dans l'arbre taxonomique, en restant COHÉRENT (l'ordre doit appartenir
     à la classe prédite, etc.) et en s'arrêtant dès que la confiance < seuil.

Statuts possibles par niveau :
  ok          : prédiction retenue
  incertain   : confiance sous le seuil -> on s'arrête là
  non couvert : aucune catégorie connue du modèle à ce niveau pour cette branche
                (ex. un Trochida : le modèle ne connaît que Haliotis et Pinctada en genre)

Sortie : predictions/micro_jury.csv

    python -m src.micro.predict
"""
import joblib
import numpy as np
import pandas as pd

import config
from src.micro.evaluate import LEVELS, load_features

MODEL = config.MODELS_DIR / "micro" / "micro_model.joblib"


def probas_par_niveau(bundle, X):
    """Probabilités par image pour chaque niveau -> {niveau: DataFrame (images x catégories)}."""
    out = {}
    for level, info in bundle["niveaux"].items():
        clf = info["clf"]
        out[level] = pd.DataFrame(clf.predict_proba(X), columns=clf.classes_)
    return out


def identifier(bundle, probas_moyennes):
    """Descente hiérarchique cohérente à partir des probabilités moyennes d'un coquillage.

    probas_moyennes : {niveau: Series (catégorie -> probabilité)}
    Renvoie une liste de dicts {niveau, prediction, confiance, statut}.
    """
    seuil, parents = bundle["seuil_confiance"], bundle["parents"]
    resultat, parent_pred, arret = [], None, False
    for level in LEVELS:
        if arret:
            resultat.append({"niveau": level, "prediction": None, "confiance": None, "statut": "—"})
            continue
        p = probas_moyennes[level].copy()
        if parent_pred is not None:                       # garder les catégories de la bonne branche
            p = p[[parents[level].get(c) == parent_pred for c in p.index]]
        if p.empty or p.sum() == 0:
            resultat.append({"niveau": level, "prediction": None, "confiance": None,
                             "statut": "non couvert"})
            arret = True
            continue
        # On choisit dans la bonne branche, mais la confiance reste la probabilité BRUTE
        # du classifieur : si une seule catégorie reste, on n'affiche pas un faux 100 %.
        label = p.idxmax()
        conf = float(probas_moyennes[level][label])
        statut = "ok" if conf >= seuil else "incertain"
        resultat.append({"niveau": level, "prediction": label,
                         "confiance": round(conf, 3), "statut": statut})
        if statut != "ok":
            arret = True
        parent_pred = label
    return resultat


def resume(resultat):
    """Phrase lisible : « Bivalve > Pteriida > Pinctada (espèce incertaine) »."""
    sure = [r["prediction"] for r in resultat if r["statut"] == "ok"]
    texte = " > ".join(sure) if sure else "indéterminé"
    stop = next((r for r in resultat if r["statut"] in ("incertain", "non couvert")), None)
    if stop:
        texte += f" ({stop['niveau']} {stop['statut']})"
    return texte


def main():
    bundle = joblib.load(MODEL)
    df, X = load_features([bundle["features"]])
    test = df["split"] == "test"
    meta, Xt = df[test].reset_index(drop=True), X[test.values]
    probas = probas_par_niveau(bundle, Xt)

    lignes = []
    print(f"Prédictions micro du jeu jury (seuil de confiance {bundle['seuil_confiance']})\n")
    for ind, idx in meta.groupby("individu_id").groups.items():
        moy = {lv: probas[lv].loc[idx].mean() for lv in LEVELS}
        res = identifier(bundle, moy)
        ligne = {"individu_id": ind, "n_images": len(idx), "identification": resume(res)}
        for r in res:
            ligne[f"{r['niveau']}_prediction"] = r["prediction"]
            ligne[f"{r['niveau']}_confiance"] = r["confiance"]
            ligne[f"{r['niveau']}_statut"] = r["statut"]
        lignes.append(ligne)
        print(f"  {ind:12s} ({len(idx):3d} images) → {ligne['identification']}")

    out = config.PREDICTIONS_DIR / "micro_jury.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lignes).to_csv(out, index=False)
    print(f"\n✅ Prédictions → {out}")
    print("ℹ️  Vérification : lot20_ind3 est étiqueté Gasteropode > Trochida (> Monodonta) "
          "dans le jeu macro d'entraînement.")


if __name__ == "__main__":
    main()
