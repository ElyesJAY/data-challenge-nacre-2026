"""Étape 7a — Entraînement et sauvegarde du MODÈLE FINAL micro.

Choix retenus (d'après les expériences de results/micro_resultats.csv) :
  - features  : DINOv2 ViT-S/14, couleur normalisée + patches (vits14_colornorm_patches)
  - unité     : image, les 3 grossissements (l'app accepte une photo à n'importe quel zoom)
  - un classifieur par niveau, entraîné sur TOUS les coquillages d'entraînement

Niveaux :
  classe, ordre, genre : catégories validées par lot (>= 3 coquillages, >= 2 lots)
  espece               : EXPLORATOIRE (chaque espèce n'existe que dans un lot)

Sorties (petits fichiers, suivis par Git) :
  models/micro/micro_model.joblib       classifieurs + taxonomie + réglages
  models/micro/micro_references.joblib  fiche moyenne de chaque coquillage de référence
                                         (pour afficher « les coquillages les plus proches »)

    python -m src.micro.train_final
"""
import joblib
import numpy as np

import config
from src.micro.classifier import make_classifier
from src.micro.evaluate import LEVELS, eligible_classes, load_features

FEATURES = "vits14_colornorm_patches"
DINOV2 = "dinov2_vits14"
APPROACH = "colornorm_patches"          # fonction prepare() de src/micro/features_colornorm_patches.py
SEUIL_CONFIANCE = 0.65                  # en dessous : « incertain », on s'arrête à ce niveau
OUT_DIR = config.MODELS_DIR / "micro"


def taxonomy_parents(train):
    """Lien enfant -> parent pour vérifier la cohérence (ex. ordre Pteriida -> classe Bivalve)."""
    parents = {}
    for child, parent in zip(LEVELS[1:], LEVELS[:-1]):
        pairs = train.dropna(subset=[child, parent]).drop_duplicates(child)
        parents[child] = dict(zip(pairs[child], pairs[parent]))
    return parents


def main():
    df, X = load_features([FEATURES])
    is_train = (df["split"] == "train").values
    train = df[is_train]

    bundle = {"features": FEATURES, "dinov2": DINOV2, "approche": APPROACH,
              "seuil_confiance": SEUIL_CONFIANCE, "niveaux": {},
              "parents": taxonomy_parents(train)}

    print(f"Modèle final micro — features {FEATURES}\n")
    for level in LEVELS:
        cv = "individu" if level == "espece" else "lot"
        classes, _ = eligible_classes(train, level, cv)
        mask = is_train & df[level].isin(classes).values
        clf = make_classifier().fit(X[mask], df.loc[mask, level].values)
        n_ind = df.loc[mask, "individu_id"].nunique()
        statut = "exploratoire" if level == "espece" else "validé par lot"
        bundle["niveaux"][level] = {"clf": clf, "classes": classes,
                                    "n_coquillages": n_ind, "statut": statut}
        print(f"  [{level:7s}] {len(classes)} catégories, {n_ind} coquillages, "
              f"{mask.sum()} images ({statut}) : {classes}")

    # Fiches de référence : moyenne des images de chaque coquillage d'entraînement
    refs = (train.assign(_i=np.arange(len(train)))
            .groupby("individu_id")
            .agg(lot=("lot", "first"), **{lv: (lv, "first") for lv in LEVELS}, idx=("_i", list)))
    Xtr = X[is_train]
    refs["fiche"] = [Xtr[i].mean(0) for i in refs["idx"]]
    references = {"meta": refs.drop(columns=["idx", "fiche"]).reset_index(),
                  "fiches": np.stack(refs["fiche"].values)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUT_DIR / "micro_model.joblib")
    joblib.dump(references, OUT_DIR / "micro_references.joblib")
    print(f"\n✅ Modèle      → {OUT_DIR / 'micro_model.joblib'}")
    print(f"✅ Références  → {OUT_DIR / 'micro_references.joblib'} ({len(refs)} coquillages)")


if __name__ == "__main__":
    main()
