"""Robustesse de la classification macro (classify_macro) et de la prédiction d'ind6 (predict_macro).

Scénarios comparés (mêmes modèles, mêmes hyperparamètres fixes, rien n'est ajusté sur ind6) :
  - reference : 10 angles (0-90°), imagettes DINOv2 à >= 90 % de nacre ;
  - sans_90   : on retire la série 90°, peu fiable pour ind5 et ind6 (poses exclues à la fusion).
                Les descripteurs angulaires sont RECALCULÉS sur 0-80° (pic, lobe, déplacement...).

Si une conclusion change entre les deux scénarios, elle n'est pas présentable comme solide.

Exécution :
    python -m src.macro.robustesse_macro          # ~3 min
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.macro.classify_macro import TRAIN, loio  # noqa: E402
from src.macro.features_macro import N_BLOCS, angular_features, load_individual, spatial_blocks  # noqa: E402
from src.macro.predict_macro import class_configs, resemblance  # noqa: E402
from src.macro.tables_macro import TAXO, all_tables  # noqa: E402

RES = config.RESULTS_DIR


def angular_table_subset(angles: list[int]) -> pd.DataFrame:
    """Descripteurs angulaires recalculés sur un sous-ensemble d'angles (calcul déterministe,
    sans paramètre appris : on peut l'appliquer à ind6)."""
    rows = []
    for ind in range(1, 7):
        mask, data = load_individual(ind)
        data = {a: d for a, d in data.items() if a in angles}
        blocks = spatial_blocks(mask)
        regions = {"tout": mask, **{f"b{k}": blocks == k for k in range(N_BLOCS)}}
        for rname, region in regions.items():
            g = angular_features(data, region)
            if g:
                rows.append({"individu": ind, "bloc": rname, **g})
    return pd.DataFrame(rows).set_index(["individu", "bloc"]).drop(columns=["n_pixels"]).astype(float)


def evaluate(tabs: dict) -> tuple[pd.DataFrame, dict]:
    true = {i: int(TAXO.loc[i, "classe"] == "Bivalve") for i in TRAIN}
    cache: dict = {}
    score = loio(tabs, true, cache).groupby("config", sort=False)["correct"].sum()
    perm = pd.DataFrame({biv: loio(tabs, {i: int(i in biv) for i in TRAIN}, cache)
                         .groupby("config", sort=False)["correct"].sum()
                         for biv in combinations(TRAIN, 2)})
    p_max = (perm.max(axis=0).values[None, :] >= score.values[:, None]).mean(axis=1)
    cls = pd.DataFrame({"bien_classes_sur_5": score.astype(int), "p_corrige_max": p_max})

    dists, votes = resemblance(tabs)
    configs = class_configs(tabs)
    d = dists.set_index("famille")
    ind6 = {
        **{f"plus_proche_{f}": int(d.loc[f, "plus_proche"]) for f in d.index},
        **{f"hors_domaine_{f}": bool(d.loc[f, "dist_plus_proche"] > d.loc[f, "dist_plus_proche_max_entre_connus"])
           for f in d.index},
        **{f"votes_blocs_{f}": votes[votes.famille == f]["individu_le_plus_proche"].value_counts().to_dict()
           for f in d.index},
        "configs_gasteropode": int((configs.prediction == "Gasteropode").sum()),
        "configs_bivalve": int((configs.prediction == "Bivalve").sum()),
        "configs_egalite": int((configs.prediction == "Egalite").sum()),
        "p_bivalve_median": float(configs.p_bivalve.median()),
        "classif_meilleur_score": int(score.max()),
        "classif_score_moyen": float(score.mean()),
        "classif_meilleur_p_corrige": float(p_max.min()),
        "classif_rang_vraie_partition_moyen": float(
            perm.rank(axis=1, ascending=False, method="min")[(1, 2)].mean()),
    }
    return cls, ind6


def main() -> None:
    all_angles = list(range(0, 100, 10))
    sans_90 = [a for a in all_angles if a != 90]
    scen = {"reference": all_tables(),
            "sans_90": all_tables(sans_90, angulaire=angular_table_subset(sans_90))}
    cls_all, ind6_all = {}, {}
    for name, tabs in scen.items():
        print(f"Scénario {name}...", flush=True)
        cls_all[name], ind6_all[name] = evaluate(tabs)
    cls = pd.concat(cls_all, axis=1)
    ind6 = pd.DataFrame(ind6_all)
    cls.to_csv(RES / "macro_robustesse_classification.csv")
    ind6.to_csv(RES / "macro_robustesse_ind6.csv")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print("\n=== Classification LOIO (bien classés /5, p corrigé max sur 36 configs) ===")
    print(cls.round(2).to_string())
    print("\n=== Synthèse + prédiction ind6 ===")
    print(ind6.to_string())


if __name__ == "__main__":
    main()
