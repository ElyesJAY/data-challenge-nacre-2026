"""Prédiction macro pour l'individu du jury (lot20_ind6).

Règle : TOUT paramètre est appris sur ind1-5 (calibration, balance des blancs de référence,
standardisation, sélection, ACP, modèles). ind6 est seulement transformé puis comparé.

A. Ressemblance par famille : distance d'ind6 à chaque individu connu (standardisation apprise sur
   les blocs d'ind1-5 ; cosinus pour DINOv2) + vote des 4 blocs d'ind6 (centroïde le plus proche,
   méthode validée à 70 % dans angles_macro pour reconnaître un individu, hasard 20 %).
B. Classe indicative : les 36 configurations de classify_macro, entraînées sur ind1-5, appliquées à ind6.
   On rapporte la DISTRIBUTION des réponses (pas la "meilleure" configuration : biais de sélection).
   Rappel : en validation, ces configurations ne font pas mieux que le hasard.
C. Contrôle de domaine : ind6 est-il plus éloigné de tous les individus connus que ceux-ci ne le
   sont entre eux ? (si oui : extrapolation, prudence).
D. Comparaison avec le micro si predictions/micro_jury.csv existe.

Exécution :  python -m src.macro.predict_macro
Sorties   :  results/macro_prediction_ind6.csv, results/macro_prediction_ind6_configs.csv,
             results/figures/macro/prediction_ind6.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.macro.classify_macro import FEATURE_SETS, fit_predict, make_fold, models  # noqa: E402
from src.macro.features_macro import COLORS  # noqa: E402
from src.macro.tables_macro import TAXO, all_tables  # noqa: E402

TRAIN = [1, 2, 3, 4, 5]
TEST = 6
BLOCS = ["b0", "b1", "b2", "b3"]
FAMILLES = ["signature", "angulaire", "dinov2"]   # texture écartée : bruit (analyse_features_macro)
RES = config.RESULTS_DIR
FIG = RES / "figures" / "macro"
NOMS = {1: "ind1 Bivalve·Ostreida", 2: "ind2 Bivalve·Anomia", 3: "ind3 Gast.·Trochida·Monodonta",
        4: "ind4 Gast.·Trochida·Calliostoma", 5: "ind5 Gast.·Lepetellida·Haliotis"}


def standardized(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    tr = df[idx.get_level_values("individu").isin(TRAIN) & idx.get_level_values("bloc").isin(BLOCS)]
    mu, sd = tr.mean(), tr.std(ddof=0).replace(0, 1)
    return ((df - mu) / sd).fillna(0.0)


def resemblance(tabs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    dist_rows, vote_rows = [], []
    for fam in FAMILLES:
        df = tabs[fam]
        if fam == "dinov2":
            X = df.div(np.linalg.norm(df.values, axis=1), axis=0)
            dist = lambda a, b: 1 - float(np.dot(a, b))  # noqa: E731
        else:
            X = standardized(df)
            dist = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
        tout = X.xs("tout", level="bloc")
        d6 = {i: dist(tout.loc[TEST].values, tout.loc[i].values) for i in TRAIN}
        # distances entre individus connus (pour le contrôle de domaine)
        nn_train = [min(dist(tout.loc[i].values, tout.loc[j].values) for j in TRAIN if j != i) for i in TRAIN]
        dist_rows.append({"famille": fam, **{f"dist_ind{i}": d6[i] for i in TRAIN},
                          "plus_proche": min(d6, key=d6.get),
                          "dist_plus_proche": min(d6.values()),
                          "dist_plus_proche_typique_entre_connus": float(np.median(nn_train)),
                          "dist_plus_proche_max_entre_connus": float(np.max(nn_train))})
        # vote des blocs d'ind6 : centroïde (blocs d'entraînement) le plus proche
        blocs = X[X.index.get_level_values("bloc").isin(BLOCS)]
        cent = blocs[blocs.index.get_level_values("individu").isin(TRAIN)].groupby(level="individu").mean()
        for (_, b), row in blocs[blocs.index.get_level_values("individu") == TEST].iterrows():
            d = {i: dist(row.values, cent.loc[i].values) for i in TRAIN}
            vote_rows.append({"famille": fam, "bloc": b, "individu_le_plus_proche": min(d, key=d.get)})
    return pd.DataFrame(dist_rows), pd.DataFrame(vote_rows)


def class_configs(tabs: dict) -> pd.DataFrame:
    y = {i: int(TAXO.loc[i, "classe"] == "Bivalve") for i in TRAIN}
    rows = []
    for fs in FEATURE_SETS:
        Xtr, Xte, itr, _ = make_fold(tabs, fs, TRAIN, [TEST])
        ytr = np.array([y[i] for i in itr.get_level_values("individu")])
        for mname, model in models().items():
            p = float(np.mean(fit_predict(mname, model, Xtr, ytr, Xte)))
            rows.append(dict(features=fs, modele=mname, p_bivalve=p,
                             prediction="Egalite" if abs(p - 0.5) < 1e-9 else ("Bivalve" if p > 0.5 else "Gasteropode")))
    return pd.DataFrame(rows)


def micro_comparison() -> str:
    f = config.PREDICTIONS_DIR / "micro_jury.csv"
    if not f.exists():
        return "predictions/micro_jury.csv absent : lancer src/micro/predict.py pour comparer."
    m = pd.read_csv(f)
    sel = m[m.astype(str).apply(lambda r: r.str.contains("lot20_ind6|^6$", regex=True)).any(axis=1)]
    return sel.to_string(index=False) if len(sel) else f"ind6 introuvable dans {f.name} : colonnes {list(m.columns)}"


def main() -> None:
    tabs = all_tables()
    dists, votes = resemblance(tabs)
    configs = class_configs(tabs)
    val = pd.read_csv(RES / "macro_classification.csv")
    configs = configs.merge(val[["features", "modele", "bien_classes_sur_5", "p_permutation_exact"]],
                            on=["features", "modele"], how="left")

    vote_counts = votes.groupby(["famille", "individu_le_plus_proche"]).size().unstack(fill_value=0)
    gast = (configs["prediction"] == "Gasteropode").mean()
    gast_3plus = (configs[configs["bien_classes_sur_5"] >= 3]["prediction"] == "Gasteropode").mean()

    summary = pd.DataFrame([{
        "individu": "lot20_ind6",
        "plus_proche_signature": dists.set_index("famille").loc["signature", "plus_proche"],
        "plus_proche_angulaire": dists.set_index("famille").loc["angulaire", "plus_proche"],
        "plus_proche_dinov2": dists.set_index("famille").loc["dinov2", "plus_proche"],
        "part_configs_gasteropode": gast,
        "part_configs_gasteropode_parmi_celles_a_3sur5_ou_plus": gast_3plus,
        "p_bivalve_median": configs["p_bivalve"].median(),
    }])
    RES.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RES / "macro_prediction_ind6.csv", index=False)
    configs.to_csv(RES / "macro_prediction_ind6_configs.csv", index=False)
    dists.to_csv(RES / "macro_prediction_ind6_distances.csv", index=False)

    pd.set_option("display.width", 220)
    print("=== A. Ressemblance d'ind6 aux individus connus ===")
    print(dists.round(3).to_string(index=False))
    print("\nVote des 4 blocs d'ind6 (individu connu le plus proche) :")
    print(vote_counts.to_string())
    print("\n=== C. Contrôle de domaine ===")
    for _, r in dists.iterrows():
        flag = ("HORS DOMAINE (plus loin de tous que les connus entre eux)"
                if r["dist_plus_proche"] > r["dist_plus_proche_max_entre_connus"] else "dans le domaine")
        print(f"{r['famille']:>10} : plus proche à {r['dist_plus_proche']:.3f} "
              f"(connus entre eux : médiane {r['dist_plus_proche_typique_entre_connus']:.3f}, "
              f"max {r['dist_plus_proche_max_entre_connus']:.3f}) -> {flag}")
    print("\n=== B. Classe indicative (36 configurations entraînées sur ind1-5) ===")
    print(f"Gastéropode : {gast:.0%} des configurations ; parmi celles à >= 3/5 en validation : {gast_3plus:.0%}")
    print(configs.groupby("features")["prediction"].value_counts().unstack(fill_value=0).to_string())
    print("\n=== D. Micro ===")
    print(micro_comparison())
    plot(tabs, dists, configs)


def plot(tabs, dists, configs) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5), gridspec_kw={"width_ratios": [1.1, 1.4, 1]})
    # 1. distances
    ax = axes[0]
    w = 0.25
    for k, fam in enumerate(FAMILLES):
        r = dists.set_index("famille").loc[fam]
        vals = np.array([r[f"dist_ind{i}"] for i in TRAIN])
        vals = vals / vals.max()
        ax.bar(np.arange(5) + (k - 1) * w, vals, width=w, label=fam)
    ax.set_xticks(range(5), [NOMS[i].replace("·", "\n", 1) for i in TRAIN], fontsize=8)
    ax.set_ylabel("distance à ind6 (normalisée par famille ; bas = ressemble)")
    ax.set_title("A. À quel coquillage connu ind6 ressemble-t-il ?")
    ax.legend()
    ax.grid(alpha=.3, axis="y")

    # 2. descripteurs clés : ind6 vs plage des connus (blocs)
    keys = [("angulaire", "deplacement_couleur_p90", "déplacement de couleur\n(p90)"),
            ("angulaire", "contraste_spec_med", "contraste spéculaire\n(médiane)"),
            ("angulaire", "largeur_lobe_med", "largeur du reflet (°)"),
            ("angulaire", "pic_frac_30_60", "part des pixels à pic\nentre 30° et 60°"),
            ("signature", "sat_p90_50", "saturation p90\nà 50°")]
    ax = axes[1]
    for j, (fam, col, lab) in enumerate(keys):
        df = tabs[fam][col]
        allv = df.values
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        for i in TRAIN + [TEST]:
            s = df.xs(i, level="individu")
            v = (s.drop("tout", errors="ignore") - lo) / (hi - lo)
            t = (s.get("tout", np.nan) - lo) / (hi - lo)
            x = j + (i - 3.5) * 0.12
            ax.plot([x] * len(v), v, "_", color=COLORS[i], ms=9, alpha=.7)
            ax.plot(x, t, "*" if i == TEST else "o", color=COLORS[i], ms=15 if i == TEST else 8,
                    label=(NOMS.get(i, "ind6 (jury)") if j == 0 else None), mec="k", mew=.5)
    ax.set_xticks(range(len(keys)), [k[2] for k in keys], fontsize=9)
    ax.set_ylabel("valeur (normalisée min–max)")
    ax.set_title("Descripteurs d'irisation les plus stables : où se place ind6 ?\n(● individu entier, — ses 4 blocs)")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=.3, axis="y")

    # 3. classe indicative
    ax = axes[2]
    c = configs.sort_values("p_bivalve")
    colors = ["#2ca02c" if v >= 3 else "#bbb" for v in c["bien_classes_sur_5"]]
    ax.barh(range(len(c)), c["p_bivalve"], color=colors)
    ax.axvline(0.5, color="k", ls="--")
    ax.set_yticks(range(len(c)), [f"{a} | {b}" for a, b in zip(c["features"], c["modele"])], fontsize=6)
    ax.set_xlabel("P(Bivalve) pour ind6")
    ax.set_title(f"B. Classe indicative — {(configs.prediction == 'Gasteropode').mean():.0%} des 36 configs : "
                 f"Gastéropode\n(vert : ≥ 3/5 en validation ; AUCUNE n'est significative)")
    fig.suptitle("Prédiction macro pour lot20_ind6 — tous les paramètres appris sur ind1–5", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "prediction_ind6.png", dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    main()
