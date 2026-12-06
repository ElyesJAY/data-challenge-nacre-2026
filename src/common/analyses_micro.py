"""Analyses complémentaires du micro, demandées par l'audit (réserves 1, 2, 4) et par l'interface.

Tout est calculé en VALIDATION PAR LOT CACHÉ sur l'entraînement : le jury ne sert à rien ajuster.
Les seules lignes « jury » sont des prédictions du modèle final (inférence seule).

Sorties (petits CSV, sans nom de fichier image : versionnables)
  results/micro_cv_predictions.csv   une ligne par (grossissement, niveau, coquillage) : vrai, prédit, confiance, P(Bivalve)
  results/micro_scores.csv           scores par (grossissement, niveau) : bien classés, balanced acc,
                                     IC95 bootstrap PAR LOT (13 unités indépendantes, pas 28)
  results/micro_seuil.csv            validation a posteriori du seuil 0,65 : réussite au-dessus / en dessous
  results/micro_permutation.csv      test de permutation PAR LOT (classe), 28 coquillages
  results/micro_voisins_jury.csv     3 coquillages d'entraînement les plus proches de chaque coquillage du jury
Sorties locales (ignorées par Git, contiennent les chemins d'images)
  cache/dashboard/micro_jury_images.csv   probabilités image par image pour les coquillages du jury

    python -m src.common.analyses_micro            # ~3 min (permutations en parallèle)
    python -m src.common.analyses_micro --n-perm 0 # sans le test de permutation
"""
from __future__ import annotations

import argparse
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

import config
from src.micro.evaluate import LEVELS, MAGS, build_units, cross_validate, eligible_classes, load_features
from src.micro.predict import probas_par_niveau

warnings.filterwarnings("ignore")

FEATURES = "vits14_colornorm_patches"
NIVEAUX = ["classe", "ordre", "genre"]          # l'espèce n'est pas testable par lot
MODEL = config.MODELS_DIR / "micro" / "micro_model.joblib"
RES = config.RESULTS_DIR
DASH = config.CACHE_DIR / "dashboard"
SEED = config.SEED


# ----------------------------------------------------------------- validation par lot
def cv_all(df, X):
    rows = []
    for mag in ["all"] + MAGS:
        meta, Xu = build_units(df, X, "image", mag)
        for level in NIVEAUX:
            classes, _ = eligible_classes(meta, level, "lot")
            pred, _ = cross_validate(meta, Xu, level, classes, "lot")
            pred["grossissement"], pred["niveau"] = mag, level
            if level == "classe":
                pred["p_bivalve"] = np.where(pred["predit"] == "Bivalve", pred["confiance"], 1 - pred["confiance"])
            rows.append(pred)
    return pd.concat(rows, ignore_index=True)


def bootstrap_par_lot(pred: pd.DataFrame, n: int = 2000) -> tuple[float, float]:
    """IC95 en tirant des LOTS (unités indépendantes) avec remise, pas des coquillages."""
    rng = np.random.default_rng(SEED)
    lots = pred["lot"].unique()
    by_lot = {l: pred[pred["lot"] == l] for l in lots}
    scores = []
    for _ in range(n):
        s = pd.concat([by_lot[l] for l in rng.choice(lots, len(lots))])
        if s["vrai"].nunique() < 2:
            continue
        scores.append(balanced_accuracy_score(s["vrai"], s["predit"]))
    return tuple(np.percentile(scores, [2.5, 97.5]))


def scores(cvp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mag, level), p in cvp.groupby(["grossissement", "niveau"], sort=False):
        lo, hi = bootstrap_par_lot(p)
        rows.append({"grossissement": mag, "niveau": level, "n_categories": p["vrai"].nunique(),
                     "n_coquillages": len(p), "n_lots": p["lot"].nunique(),
                     "bien_classes": int((p["vrai"] == p["predit"]).sum()),
                     "balanced_acc": round(balanced_accuracy_score(p["vrai"], p["predit"]), 3),
                     "ic95_lot_bas": round(lo, 3), "ic95_lot_haut": round(hi, 3),
                     "hasard": round(1 / p["vrai"].nunique(), 3)})
    return pd.DataFrame(rows)


def seuil(cvp: pd.DataFrame, s: float) -> pd.DataFrame:
    """Le seuil 0,65 a été fixé a priori : on mesure APRÈS COUP ce qu'il fait en validation."""
    rows = []
    for level, p in cvp[cvp["grossissement"] == "all"].groupby("niveau", sort=False):
        ok = p["vrai"] == p["predit"]
        hi = p["confiance"] >= s
        rows.append({"niveau": level, "seuil": s, "n": len(p),
                     "n_au_dessus": int(hi.sum()), "reussite_au_dessus": round(ok[hi].mean(), 3) if hi.any() else None,
                     "n_en_dessous": int((~hi).sum()),
                     "reussite_en_dessous": round(ok[~hi].mean(), 3) if (~hi).any() else None,
                     "erreurs_sures_d_elles": ", ".join(p[hi & ~ok]["individu_id"])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- permutation par lot
def _permuted_score(meta, Xu, perm_seed):
    rng = np.random.default_rng(perm_seed)
    m = meta.copy()
    ind = m.groupby("individu_id").agg(lot=("lot", "first"), classe=("classe", "first"))
    pure = ind.groupby("lot")["classe"].nunique() == 1
    pure_lots = pure[pure].index.values
    lot_cls = ind.groupby("lot")["classe"].first()
    new_lot_cls = dict(zip(pure_lots, rng.permutation(lot_cls.loc[pure_lots].values)))
    new = {}
    for lot, g in ind.groupby("lot"):
        if lot in new_lot_cls:
            new.update({i: new_lot_cls[lot] for i in g.index})
        else:                                   # lot mixte (lot20) : mélange entre ses coquillages
            new.update(dict(zip(g.index, rng.permutation(g["classe"].values))))
    m["classe"] = m["individu_id"].map(new)
    if m.groupby("individu_id")["classe"].first().nunique() < 2:
        return np.nan
    pred, _ = cross_validate(m, Xu, "classe", ["Bivalve", "Gasteropode"], "lot")
    return balanced_accuracy_score(pred["vrai"], pred["predit"])


def permutation(df, X, real: float, n: int) -> pd.DataFrame:
    meta, Xu = build_units(df, X, "image", "all")
    meta = meta[meta["classe"].isin(["Bivalve", "Gasteropode"])]
    Xu = Xu[meta.index.values]
    meta = meta.reset_index(drop=True)
    null = Parallel(n_jobs=-1)(delayed(_permuted_score)(meta, Xu, SEED + k) for k in range(n))
    null = np.array([v for v in null if not np.isnan(v)])
    p = (1 + (null >= real).sum()) / (1 + len(null))
    return pd.DataFrame([{"niveau": "classe", "n_coquillages": meta["individu_id"].nunique(),
                          "n_permutations": len(null), "score_reel": round(real, 3),
                          "hasard_mediane": round(float(np.median(null)), 3),
                          "hasard_p95": round(float(np.percentile(null, 95)), 3),
                          "hasard_max": round(float(null.max()), 3), "p_valeur": round(p, 4)}])


# ----------------------------------------------------------------- jury (inférence seule)
def jury(df, X):
    bundle = joblib.load(MODEL)
    test = (df["split"] == "test").values
    meta = df[test].reset_index(drop=True)
    probas = probas_par_niveau(bundle, X[test])
    out = meta[["individu_id", "zone_id", "grossissement", "nettete", "cache_path"]].copy()
    for level in NIVEAUX:
        for c in probas[level].columns:
            out[f"p_{level}_{c}"] = probas[level][c].values
    DASH.mkdir(parents=True, exist_ok=True)
    out.to_csv(DASH / "micro_jury_images.csv", index=False)

    refs = joblib.load(config.MODELS_DIR / "micro" / "micro_references.joblib")
    R = refs["fiches"] / np.linalg.norm(refs["fiches"], axis=1, keepdims=True)
    rows = []
    for ind, g in meta.groupby("individu_id"):
        f = X[test][g.index.values].mean(0)
        sim = R @ (f / np.linalg.norm(f))
        for rank, j in enumerate(np.argsort(-sim)[:3], 1):
            r = refs["meta"].iloc[j]
            rows.append({"individu_id": ind, "rang": rank, "voisin": r["individu_id"],
                         "similarite_cosinus": round(float(sim[j]), 4),
                         **{lv: r[lv] for lv in ["classe", "ordre", "genre"]}})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200)
    a = ap.parse_args()
    df, X = load_features([FEATURES])

    cvp = cv_all(df, X)
    cols = ["grossissement", "niveau", "individu_id", "lot", "vrai", "predit", "confiance", "p_bivalve", "n_exemples"]
    cvp[cols].to_csv(RES / "micro_cv_predictions.csv", index=False)
    sc = scores(cvp)
    sc.to_csv(RES / "micro_scores.csv", index=False)
    print("=== Scores par lot caché (IC95 bootstrap par lot) ===")
    print(sc.to_string(index=False))

    s = joblib.load(MODEL)["seuil_confiance"]
    se = seuil(cvp, s)
    se.to_csv(RES / "micro_seuil.csv", index=False)
    print("\n=== Seuil de confiance ===")
    print(se.to_string(index=False))

    if a.n_perm:
        real = sc.query("grossissement == 'all' and niveau == 'classe'")["balanced_acc"].iloc[0]
        pe = permutation(df, X, real, a.n_perm)
        pe.to_csv(RES / "micro_permutation.csv", index=False)
        print("\n=== Permutation par lot (classe) ===")
        print(pe.to_string(index=False))

    vo = jury(df, X)
    vo.to_csv(RES / "micro_voisins_jury.csv", index=False)
    print("\n=== Voisins des coquillages du jury ===")
    print(vo.to_string(index=False))


if __name__ == "__main__":
    main()
