"""Phase 5 : classification macro au niveau CLASSE (Bivalve / Gastéropode) — validation par individu.

Protocole (fixé avant de regarder les résultats) :
- Leave-One-Individual-Out sur ind1..ind5 (ind6 n'intervient pas ici).
- Exemples d'entraînement = les 4 blocs spatiaux de chacun des 4 individus d'entraînement (16 lignes) ;
  prédiction de l'individu caché = moyenne des probabilités sur ses 4 blocs. Aucun bloc de
  l'individu caché n'est vu à l'entraînement.
- DANS chaque pli : imputation, standardisation, sélection de variables (stabilité entre/dans
  individus calculée sur les 4 individus d'entraînement, SANS étiquette), ACP DINOv2.
- Hyperparamètres FIXÉS a priori, aucun réglage (impossible honnêtement avec 4 individus).
- Classes déséquilibrées dans les plis (1 vs 3 ou 2 vs 2) : class_weight="balanced".
- Test de permutation EXACT : les 10 façons de choisir 2 "bivalves" parmi 5 individus ;
  p = part des étiquetages qui obtiennent un score >= au score réel. Correction pour la
  comparaison de nombreuses configurations : statistique "max" sur toutes les configurations.

Exécution :  python -m src.macro.classify_macro
Sorties   :  results/macro_classification.csv, results/macro_classification_predictions.csv,
             results/macro_partitions.csv, results/figures/macro/classification_*.png
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.macro.tables_macro import TAXO, all_tables  # noqa: E402

TRAIN = [1, 2, 3, 4, 5]
BLOCS = ["b0", "b1", "b2", "b3"]
K_SELECT = 8          # variables gardées par la sélection "stabilité" (dans le pli)
N_PCA_DINO = 5        # composantes ACP DINOv2 (dans le pli ; 16 exemples d'entraînement)
RES = config.RESULTS_DIR
FIG = RES / "figures" / "macro"


# ---------------------------------------------------------------- modèles (hyperparamètres fixes)
def models() -> dict:
    s = config.SEED
    return {
        "centroide": None,  # centroïde le plus proche (implémenté à la main, probas par distance)
        "knn_1": KNeighborsClassifier(n_neighbors=1),
        "logreg_L2": LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000),
        "svm_lin": SVC(kernel="linear", C=0.1, class_weight="balanced", probability=False),
        "svm_rbf": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"),
        "rf": RandomForestClassifier(n_estimators=300, max_depth=3, class_weight="balanced",
                                     random_state=s, n_jobs=1),
    }


# ---------------------------------------------------------------- préparation dans le pli
def stability_select(train_df: pd.DataFrame, k: int) -> list[str]:
    """Rapport variance entre individus / dans individu, sur les SEULS individus d'entraînement."""
    means = train_df.groupby(level="individu").mean()
    within = train_df.groupby(level="individu").var(ddof=1).mean()
    ratio = (means.var(ddof=1) / within.replace(0, np.nan)).dropna()
    return list(ratio.sort_values(ascending=False).index[:k])


def blocks_of(df: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
    idx = df.index
    keep = idx.get_level_values("individu").isin(ids) & idx.get_level_values("bloc").isin(BLOCS)
    return df[keep]


def make_fold(tabs: dict, feature_set: str, train_ids: list[int], test_ids: list[int]):
    """Retourne X_train, X_test (blocs), index du test. Tout est ajusté sur train_ids."""
    parts_tr, parts_te = [], []
    # Blocs présents dans TOUTES les familles utilisées (ind4 : un bloc sans imagette DINOv2).
    used = {"angulaire": ["angulaire"], "signature": ["signature"], "texture": ["texture"],
            "irisation_sel": ["signature", "angulaire"], "dinov2_pca": ["dinov2"],
            "combi_iris_dino": ["signature", "angulaire", "dinov2"]}[feature_set]
    common = tabs[used[0]].index
    for fam in used[1:]:
        common = common.intersection(tabs[fam].index)

    def scaled(df: pd.DataFrame, cols=None):
        df = df.loc[df.index.intersection(common)].sort_index()
        tr, te = blocks_of(df, train_ids), blocks_of(df, test_ids)
        if cols is not None:
            tr, te = tr[cols], te[cols]
        imp = SimpleImputer(strategy="median").fit(tr.values)
        sc = StandardScaler().fit(imp.transform(tr.values))
        return (sc.transform(imp.transform(tr.values)), sc.transform(imp.transform(te.values)),
                tr.index, te.index)

    def irisation():
        pool = pd.concat([tabs["signature"], tabs["angulaire"]], axis=1)
        pool = pool.loc[pool.index.intersection(common)].sort_index()
        cols = stability_select(blocks_of(pool, train_ids), K_SELECT)
        return scaled(pool, cols)

    def dino():
        tr, te, itr, ite = scaled(tabs["dinov2"])
        pca = PCA(N_PCA_DINO, random_state=config.SEED).fit(tr)
        return pca.transform(tr), pca.transform(te), itr, ite

    builders = {
        "angulaire": lambda: [scaled(tabs["angulaire"])],
        "signature": lambda: [scaled(tabs["signature"])],
        "texture": lambda: [scaled(tabs["texture"])],
        "irisation_sel": lambda: [irisation()],
        "dinov2_pca": lambda: [dino()],
        "combi_iris_dino": lambda: [irisation(), dino()],
    }
    blocks = builders[feature_set]()
    for tr, te, itr, ite in blocks:
        parts_tr.append(tr)
        parts_te.append(te)
    return np.hstack(parts_tr), np.hstack(parts_te), itr, ite


FEATURE_SETS = ["angulaire", "signature", "texture", "irisation_sel", "dinov2_pca", "combi_iris_dino"]


def fit_predict(name: str, model, Xtr, ytr, Xte) -> np.ndarray:
    """Probabilité d'être 'Bivalve' pour chaque bloc de test."""
    if name == "centroide":
        cb, cg = Xtr[ytr == 1].mean(0), Xtr[ytr == 0].mean(0)
        db, dg = np.linalg.norm(Xte - cb, axis=1), np.linalg.norm(Xte - cg, axis=1)
        return 1 / (1 + np.exp(db - dg))
    model.fit(Xtr, ytr)
    if hasattr(model, "predict_proba") and name != "knn_1":
        return model.predict_proba(Xte)[:, list(model.classes_).index(1)]
    if hasattr(model, "decision_function"):
        return 1 / (1 + np.exp(-model.decision_function(Xte)))
    return model.predict(Xte).astype(float)


def loio(tabs: dict, labels: dict[int, int], cache: dict) -> pd.DataFrame:
    """labels : individu -> 1 (Bivalve) / 0. Retourne les prédictions par individu caché et config."""
    rows = []
    for test in TRAIN:
        train_ids = [i for i in TRAIN if i != test]
        for fs in FEATURE_SETS:
            key = (fs, test)
            if key not in cache:  # les caractéristiques du pli ne dépendent pas des étiquettes
                cache[key] = make_fold(tabs, fs, train_ids, [test])
            Xtr, Xte, itr, _ = cache[key]
            ytr = np.array([labels[i] for i in itr.get_level_values("individu")])
            for mname, model in models().items():
                p = float(np.mean(fit_predict(mname, model, Xtr, ytr, Xte)))
                rows.append(dict(config=f"{fs} | {mname}", features=fs, modele=mname, individu=test,
                                 p_bivalve=p, pred=int(p >= 0.5), vrai=labels[test]))
    out = pd.DataFrame(rows)
    out["correct"] = out["pred"] == out["vrai"]
    return out


def main() -> None:
    tabs = all_tables()
    true = {i: int(TAXO.loc[i, "classe"] == "Bivalve") for i in TRAIN}
    cache: dict = {}

    preds = loio(tabs, true, cache)
    score = preds.groupby("config", sort=False)["correct"].sum()

    # Test de permutation exact : 10 étiquetages "2 bivalves parmi 5"
    partitions = list(combinations(TRAIN, 2))
    perm_scores = {}
    for biv in partitions:
        lab = {i: int(i in biv) for i in TRAIN}
        perm_scores[biv] = loio(tabs, lab, cache).groupby("config", sort=False)["correct"].sum()
    perm = pd.DataFrame(perm_scores)                       # config x partition
    true_key = tuple(i for i in TRAIN if true[i] == 1)
    p_exact = (perm.values >= score.values[:, None]).mean(axis=1)
    best_per_partition = perm.max(axis=0)                  # statistique max sur les configurations
    p_max = (best_per_partition.values[None, :] >= score.values[:, None]).mean(axis=1)

    summary = pd.DataFrame({
        "features": preds.groupby("config", sort=False)["features"].first(),
        "modele": preds.groupby("config", sort=False)["modele"].first(),
        "bien_classes_sur_5": score.astype(int),
        "p_permutation_exact": p_exact,
        "p_corrige_max": p_max,
        "rang_partition_reelle_sur_10": perm.rank(axis=1, ascending=False, method="min")[true_key].astype(int),
    })
    for i in TRAIN:
        summary[f"P(biv) ind{i}"] = preds[preds["individu"] == i].set_index("config")["p_bivalve"]
    summary = summary.sort_values(["bien_classes_sur_5", "p_permutation_exact"], ascending=[False, True])
    RES.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RES / "macro_classification.csv")
    preds.to_csv(RES / "macro_classification_predictions.csv", index=False)

    # Quelles partitions 2/3 les caractéristiques macro "apprennent"-elles le mieux ?
    part = pd.DataFrame({
        "partition_2_individus": [f"{{{a},{b}}}" for a, b in partitions],
        "signification": [describe(p) for p in partitions],
        "score_moyen_toutes_configs": perm.mean(axis=0).values,
        "meilleur_score": perm.max(axis=0).values,
        "nb_configs_5_sur_5": (perm == 5).sum(axis=0).values,
    }).sort_values("score_moyen_toutes_configs", ascending=False)
    part.to_csv(RES / "macro_partitions.csv", index=False)

    pd.set_option("display.width", 250)
    print("Hasard : 2.5/5 en moyenne. Classe majoritaire du pli : 0/5 (artefact connu du LOIO).")
    print("\n=== Classification Bivalve / Gastéropode — LOIO, 5 individus ===")
    print(summary.round(3).to_string())
    print("\n=== Les 10 partitions 2 contre 3 : lesquelles les caractéristiques macro reproduisent-elles ? ===")
    print(part.round(2).to_string(index=False))
    plot(summary, part)


def describe(p: tuple[int, int]) -> str:
    names = {1: "Ostreida", 2: "Anomia", 3: "Monodonta", 4: "Calliostoma", 5: "Haliotis"}
    tag = {(1, 2): "  <- vraie CLASSE (bivalves)", (3, 4): "  <- ORDRE Trochida"}.get(p, "")
    return f"{names[p[0]]} + {names[p[1]]}{tag}"


def plot(summary: pd.DataFrame, part: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), gridspec_kw={"width_ratios": [1.3, 1]})
    piv = summary.pivot_table(index="features", columns="modele", values="bien_classes_sur_5")
    piv = piv.loc[[f for f in FEATURE_SETS if f in piv.index]]
    ax = axes[0]
    im = ax.imshow(piv.values, cmap="RdYlGn", vmin=0, vmax=5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{int(piv.values[i, j])}/5", ha="center", va="center", fontsize=11)
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_title("Bivalve vs Gastéropode — individus bien classés (LOIO)\n"
                 "hasard = 2.5/5 ; même 5/5 ne donne que p = 0.10 (10 étiquetages possibles)")
    fig.colorbar(im, ax=ax, fraction=.03)
    ax = axes[1]
    colors = ["#d62728" if "CLASSE" in s else "#2ca02c" if "Trochida" in s else "#999" for s in part["signification"]]
    ax.barh(part["signification"], part["score_moyen_toutes_configs"], color=colors)
    ax.axvline(2.5, color="k", ls="--", lw=1, label="hasard")
    ax.invert_yaxis()
    ax.set_xlabel("individus bien classés (moyenne sur toutes les configurations)")
    ax.set_title("Quelle répartition 2 contre 3 le macro reproduit-il le mieux ?\n(rouge : vraie classe ; vert : ordre Trochida)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "classification_loio.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
