"""Étape 4 — Évaluation honnête des classifieurs (micro).

Principe :
  - classifieur : défini dans classifier.py ; un nouveau classifieur vierge est
    entraîné à chaque tour, sur l'entraînement seulement (pas de fuite) ;
  - validation  : un LOT entier laissé de côté à chaque tour (--cv lot, défaut),
                  ou un coquillage laissé de côté (--cv individu) pour comparer ;
  - vote        : moyenne des probabilités de toutes les images (ou zones)
                  d'un même coquillage -> une réponse par coquillage ;
  - scores      : calculés par COQUILLAGE (balanced accuracy, F1 macro),
                  avec intervalle de confiance à 95 % (bootstrap) et niveau hasard.

Unités :
  --unit image : chaque image est un exemple (768 nombres)
  --unit zone  : les 3 grossissements d'une même zone sont collés (3 x 768 nombres)

Exemples :
  python -m src.micro.evaluate --features vits14_global
  python -m src.micro.evaluate --features vits14_colornorm_patches --unit zone
  python -m src.micro.evaluate --features vits14_global --mag x500
  python -m src.micro.evaluate --features vits14_global --cv individu

Sorties :
  results/micro_resultats.csv          une ligne par (expérience, niveau) — scores agrégés
  results/figures/micro_cm_*.png       matrices de confusion
  cache/micro/predictions/*.csv        prédictions par coquillage (ignoré par Git)
"""
import argparse
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score, f1_score

import config
from src.micro.classifier import make_classifier

warnings.filterwarnings("ignore")

INDEX = config.CACHE_DIR / "micro" / "index_micro.csv"
LEVELS = ["classe", "ordre", "genre", "espece"]
MAGS = ["x200", "x500", "x1500"]
MIN_INDIVIDUS = 3          # une catégorie doit avoir au moins 3 coquillages
SEED = config.SEED


# ----------------------------------------------------------------- données
def load_features(names):
    """Charge un ou plusieurs fichiers de features et les colle bout à bout."""
    df = pd.read_csv(INDEX)
    # L'espèce seule est ambiguë : « margaritifera » existe chez Pinctada ET chez
    # Margaritifera -> on utilise le nom complet « Genre espece ».
    has_both = df["genre"].notna() & df["espece"].notna()
    df["espece"] = np.where(has_both, df["genre"] + " " + df["espece"], np.nan)
    blocks = []
    for name in names:
        path = config.FEATURES_DIR / f"micro_{name}.npz"
        if not path.exists():
            path = config.FEATURES_DIR / f"micro_vits14_{name}.npz"
        d = np.load(path, allow_pickle=True)
        assert (d["cache_path"] == df["cache_path"].values).all(), f"{path} désaligné avec l'index"
        blocks.append(d["X"])
    return df, np.hstack(blocks)


def build_units(df, X, unit, mag):
    """Renvoie (meta, X) au niveau image ou zone, pour le jeu d'entraînement."""
    df = df[df["split"] == "train"]
    if unit == "image":
        if mag != "all":
            df = df[df["grossissement"] == mag]
        return df.reset_index(drop=True), X[df.index.values]

    # unit == zone : les 3 grossissements d'une zone collés dans un ordre fixe
    rows, feats = [], []
    for zid, g in df.groupby("zone_id"):
        by_mag = dict(zip(g["grossissement"], g.index))
        if not all(m in by_mag for m in MAGS):
            continue
        rows.append(g.iloc[0])
        feats.append(np.concatenate([X[by_mag[m]] for m in MAGS]))
    return pd.DataFrame(rows).reset_index(drop=True), np.stack(feats)


def eligible_classes(meta, level, cv):
    """Catégories utilisables : >= MIN_INDIVIDUS coquillages (et >= 2 lots si cv=lot)."""
    ind = meta.dropna(subset=[level]).groupby("individu_id").agg(
        label=(level, "first"), lot=("lot", "first"))
    stats = ind.groupby("label").agg(n_ind=("lot", "size"), n_lots=("lot", "nunique"))
    ok = stats["n_ind"] >= MIN_INDIVIDUS
    if cv == "lot":
        ok &= stats["n_lots"] >= 2
    return sorted(stats.index[ok]), stats


# ----------------------------------------------------------------- évaluation
def cross_validate(meta, X, level, classes, cv):
    """Un groupe (lot ou coquillage) laissé de côté à chaque tour ; vote par coquillage."""
    m = meta[level].isin(classes).values
    meta, X = meta[m].reset_index(drop=True), X[m]
    y = meta[level].values
    groups = meta["lot" if cv == "lot" else "individu_id"].values

    preds, img_correct = [], []
    for g in np.unique(groups):
        test = groups == g
        clf = make_classifier().fit(X[~test], y[~test])
        proba = clf.predict_proba(X[test])
        img_correct.extend(clf.classes_[proba.argmax(1)] == y[test])
        P = pd.DataFrame(proba, columns=clf.classes_)
        P["individu_id"] = meta.loc[test, "individu_id"].values
        for ind, p in P.groupby("individu_id"):
            mean = p.drop(columns="individu_id").mean()
            preds.append({"individu_id": ind, "lot": meta.loc[meta.individu_id == ind, "lot"].iloc[0],
                          "vrai": meta.loc[meta.individu_id == ind, level].iloc[0],
                          "predit": mean.idxmax(), "confiance": round(float(mean.max()), 3),
                          "n_exemples": len(p)})
    return pd.DataFrame(preds), float(np.mean(img_correct))


def bootstrap_ci(y_true, y_pred, n=1000):
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y_true))
    scores = [balanced_accuracy_score(y_true[s], y_pred[s])
              for s in (rng.choice(idx, len(idx)) for _ in range(n))]
    return np.percentile(scores, [2.5, 97.5])


def save_confusion(pred, classes, run, level):
    fig, ax = plt.subplots(figsize=(1.4 * len(classes) + 2, 1.2 * len(classes) + 2))
    ConfusionMatrixDisplay.from_predictions(pred["vrai"], pred["predit"], labels=classes,
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{level} — {run}\n(en nombre de coquillages)", fontsize=9)
    ax.set_xlabel("Prédit"); ax.set_ylabel("Vrai")
    plt.xticks(rotation=30, ha="right")
    out = config.RESULTS_DIR / "figures" / f"micro_cm_{run}_{level}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    return out


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=["vits14_global"],
                    help="un ou plusieurs jeux de features (collés bout à bout)")
    ap.add_argument("--unit", default="image", choices=["image", "zone"])
    ap.add_argument("--mag", default="all", choices=["all"] + MAGS,
                    help="grossissement (seulement pour --unit image)")
    ap.add_argument("--cv", default="lot", choices=["lot", "individu"])
    ap.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    a = ap.parse_args()

    run = f"{'+'.join(a.features)}_{a.unit}_{a.mag}_cv-{a.cv}"
    df, X_all = load_features(a.features)
    meta, X = build_units(df, X_all, a.unit, a.mag)
    print(f"\n=== {run} ===  ({len(meta)} exemples, {X.shape[1]} nombres chacun, "
          f"{meta.individu_id.nunique()} coquillages)\n")

    rows = []
    for level in a.levels:
        classes, stats = eligible_classes(meta, level, a.cv)
        if len(classes) < 2:
            print(f"[{level}] ⏭  ignoré : moins de 2 catégories utilisables avec cv={a.cv}")
            print("        " + stats.to_string().replace("\n", "\n        "))
            continue
        excluded = sorted(set(stats.index) - set(classes))
        pred, img_acc = cross_validate(meta, X, level, classes, a.cv)
        yt, yp = pred["vrai"].values, pred["predit"].values
        bacc = balanced_accuracy_score(yt, yp)
        lo, hi = bootstrap_ci(yt, yp)
        f1 = f1_score(yt, yp, average="macro")
        chance = 1 / len(classes)
        cm_path = save_confusion(pred, classes, run, level)

        pred_dir = config.CACHE_DIR / "micro" / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred.to_csv(pred_dir / f"{run}_{level}.csv", index=False)

        ok = int((yt == yp).sum())
        print(f"[{level}] {ok}/{len(pred)} coquillages bien classés | "
              f"balanced acc = {bacc:.2f}  (IC95 {lo:.2f}–{hi:.2f}) | F1 = {f1:.2f} | "
              f"hasard = {chance:.2f} | précision par image = {img_acc:.2f}")
        print(f"         catégories : {classes}" + (f" | exclues : {excluded}" if excluded else ""))
        wrong = pred[pred.vrai != pred.predit]
        for _, r in wrong.iterrows():
            print(f"          {r.individu_id} : vrai={r.vrai}, prédit={r.predit} (conf. {r.confiance})")

        rows.append({"date": datetime.now().isoformat(timespec="seconds"),
                     "features": "+".join(a.features), "unite": a.unit, "grossissement": a.mag,
                     "cv": a.cv, "niveau": level, "n_categories": len(classes),
                     "n_coquillages": len(pred), "bien_classes": ok,
                     "balanced_acc": round(bacc, 3), "ic95_bas": round(lo, 3), "ic95_haut": round(hi, 3),
                     "f1_macro": round(f1, 3), "hasard": round(chance, 3),
                     "precision_image": round(img_acc, 3)})

    if rows:
        out = config.RESULTS_DIR / "micro_resultats.csv"
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"\n✅ Scores ajoutés à {out}")
        print(f"✅ Matrices de confusion dans {config.RESULTS_DIR / 'figures'}")


if __name__ == "__main__":
    main()
