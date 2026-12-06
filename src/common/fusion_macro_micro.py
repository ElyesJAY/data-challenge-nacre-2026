"""Fusion des résultats macro et micro.
Principe : LE MICRO DÉCIDE, LE MACRO VÉRIFIE.
Le micro est validé sur 13 lots jamais vus ; le macro n'a que 5 individus et son classifieur est au
niveau du hasard. On ne fusionne donc pas les deux dans un modèle appris ; on teste des règles
simples, FIXÉES A PRIORI, sans aucun poids ajusté.

1. Validation des règles sur lot20_ind1-5 (les seuls coquillages d'entraînement vus en macro ET micro)
   - micro : P(Bivalve) prédite avec le lot20 ENTIER mis de côté (validation par lot) ;
   - macro : P(Bivalve) prédite avec l'individu mis de côté (LOIO), médiane des 36 configurations
             (même agrégat que pour ind6 ; pas de « meilleure » configuration choisie après coup).
   Limite : conditions proches mais pas identiques à ind6 (pour ind6, le micro final a vu
   lot20_ind1-5 et le macro apprend sur 5 individus, contre 4 en validation).

   Règles :
     micro_seul     : P_micro
     moyenne        : (P_micro + P_macro) / 2
     micro_arbitre  : P_micro si sa confiance >= seuil du modèle micro, sinon P_macro

2. lot20_ind6 : les trois règles, plus une analyse de SENSIBILITÉ par grossissement (micro x200,
   x500, x1500 séparément), affichée à côté de la fiabilité de chaque grossissement mesurée en
   validation par lot. Cette analyse NE CHANGE PAS le verdict : choisir maintenant le grossissement
   qui « tranche » reviendrait à ajuster la réponse sur le coquillage du jury.

3. Verdict final des 4 coquillages du jury (règle fixée a priori) :
     - Identifié    : le micro descend au moins jusqu'à la classe avec une confiance >= seuil ;
     - Indéterminé  : confiance micro sous le seuil dès la classe ;
     le macro (ind6 seulement) est rapporté comme INDICE de ressemblance, jamais comme décision.

ind6 n'est utilisé pour ajuster aucune étape.

Prérequis : python run_micro.py (features, modèle, micro_jury.csv, micro_scores.csv)
            et les résultats macro (python run_macro.py).

    python -m src.common.fusion_macro_micro
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.macro.tables_macro import TAXO  # noqa: E402
from src.micro.evaluate import build_units, cross_validate, load_features  # noqa: E402
from src.micro.predict import probas_par_niveau  # noqa: E402

RES = config.RESULTS_DIR
MICRO_MODEL = config.MODELS_DIR / "micro" / "micro_model.joblib"
TRAIN = [1, 2, 3, 4, 5]
REGLES = ["micro_seul", "moyenne", "micro_arbitre"]
NOMS_REGLES = {"micro_seul": "Micro seul", "moyenne": "Moyenne micro + macro",
               "micro_arbitre": "Micro, arbitré par le macro s'il hésite"}


def _bundle():
    return joblib.load(MICRO_MODEL)


def micro_lot20_held_out(features: str) -> pd.Series:
    """P(Bivalve) micro de lot20_ind1-5, lot20 entier mis de côté (validation par lot de evaluate.py)."""
    df, X = load_features([features])
    meta, Xu = build_units(df, X, "image", "all")
    pred, _ = cross_validate(meta, Xu, "classe", ["Bivalve", "Gasteropode"], "lot")
    pred = pred[pred["individu_id"].str.startswith("lot20_")].copy()
    pred["p_bivalve"] = np.where(pred["predit"] == "Bivalve", pred["confiance"], 1 - pred["confiance"])
    pred["individu"] = pred["individu_id"].str.extract(r"ind(\d+)")[0].astype(int)
    return pred.set_index("individu")["p_bivalve"]


def macro_loio() -> pd.Series:
    p = pd.read_csv(RES / "macro_classification_predictions.csv")
    return p.groupby("individu")["p_bivalve"].median()


def micro_jury() -> pd.DataFrame:
    return pd.read_csv(config.PREDICTIONS_DIR / "micro_jury.csv").set_index("individu_id")


def p_bivalve_micro(row: pd.Series) -> float:
    return float(row["classe_confiance"] if row["classe_prediction"] == "Bivalve" else 1 - row["classe_confiance"])


def rules(p_micro: float, p_macro: float, seuil: float) -> dict[str, float]:
    sure = max(p_micro, 1 - p_micro) >= seuil
    return {"micro_seul": p_micro, "moyenne": (p_micro + p_macro) / 2,
            "micro_arbitre": p_micro if sure else p_macro}


def label(p: float) -> str:
    return "Egalite" if abs(p - 0.5) < 1e-9 else ("Bivalve" if p > 0.5 else "Gasteropode")


def sensibilite_ind6(bundle) -> pd.DataFrame:
    """P(Bivalve) de lot20_ind6 par grossissement (modèle final, inférence seule) + fiabilité validée."""
    df, X = load_features([bundle["features"]])
    m = (df["individu_id"] == "lot20_ind6").values
    meta = df[m].reset_index(drop=True)
    p = probas_par_niveau(bundle, X[m])["classe"]["Bivalve"].values
    sc = pd.read_csv(RES / "micro_scores.csv").query("niveau == 'classe'").set_index("grossissement")
    rows = []
    for mag in ["x200", "x500", "x1500", "all"]:
        sel = np.ones(len(meta), bool) if mag == "all" else (meta["grossissement"] == mag).values
        rows.append({"grossissement": mag, "n_images": int(sel.sum()),
                     "p_bivalve_moyenne": round(float(p[sel].mean()), 3),
                     "images_votant_gasteropode": int((p[sel] < 0.5).sum()),
                     "validation_bien_classes": f"{sc.loc[mag, 'bien_classes']}/{sc.loc[mag, 'n_coquillages']}",
                     "validation_balanced_acc": sc.loc[mag, "balanced_acc"]})
    return pd.DataFrame(rows)


def indice_macro_ind6(p_macro: float) -> str:
    """Résumé de la ressemblance macro d'ind6, lu dans results/macro_prediction_ind6_distances.csv.

    Pour chaque famille de descripteurs : individu connu le plus proche, et « hors domaine » si ind6
    est plus loin de lui que ne le sont entre eux les individus connus les plus éloignés.
    """
    d = pd.read_csv(RES / "macro_prediction_ind6_distances.csv")
    noms = {"signature": "couleur", "angulaire": "profil angulaire", "dinov2": "DINOv2"}
    dans, hors = {}, []
    for r in d.itertuples():
        k = int(r.plus_proche)
        if r.dist_plus_proche > r.dist_plus_proche_max_entre_connus:
            hors.append(noms.get(r.famille, r.famille))
        else:
            dans.setdefault(k, []).append(noms.get(r.famille, r.famille))
    parts = [f"ressemble le plus à lot20_ind{k} ({TAXO.loc[k, 'genre']}) en {' et '.join(f)}" for k, f in dans.items()]
    if hors:
        parts.append(f"{' et '.join(hors)} hors domaine")
    return f"Macro : {' ; '.join(parts)} ; P(Bivalve) macro médiane {p_macro:.2f} (non validé)"


def verdict(mj: pd.DataFrame, seuil: float, ind6_macro: dict) -> pd.DataFrame:
    rows = []
    for ind, r in mj.iterrows():
        classe_ok = r["classe_statut"] == "ok"
        etat = "Identifié" if classe_ok else "Indéterminé"
        niveaux = [f"{lv.capitalize()} : {r[f'{lv}_prediction']} ({r[f'{lv}_confiance']:.2f})"
                   for lv in ["classe", "ordre", "genre"] if r[f"{lv}_statut"] == "ok"]
        if classe_ok:
            reponse = " > ".join(r[f"{lv}_prediction"] for lv in ["classe", "ordre", "genre"]
                                 if r[f"{lv}_statut"] == "ok")
        else:
            reponse = "Indéterminé"
        indice = ""
        if ind == "lot20_ind6":
            indice = indice_macro_ind6(ind6_macro["p"])
        rows.append({"individu_id": ind, "etat": etat, "reponse": reponse, "detail": " | ".join(niveaux),
                     "p_bivalve_micro": round(p_bivalve_micro(r), 3), "seuil": seuil,
                     "espece_exploratoire": r.get("espece_prediction") if r.get("espece_statut") == "ok" else None,
                     "indice_macro": indice, "n_images_micro": int(r["n_images"])})
    return pd.DataFrame(rows)


def main() -> None:
    bundle = _bundle()
    seuil = bundle["seuil_confiance"]
    mi, ma = micro_lot20_held_out(bundle["features"]), macro_loio()

    rows = []
    for i in TRAIN:
        r = {"individu": f"lot20_ind{i}", "vrai": TAXO.loc[i, "classe"],
             "p_bivalve_micro": mi.get(i), "p_bivalve_macro": ma.get(i)}
        for name, p in rules(r["p_bivalve_micro"], r["p_bivalve_macro"], seuil).items():
            r[f"p_{name}"], r[f"pred_{name}"] = p, label(p)
        rows.append(r)
    val = pd.DataFrame(rows)

    mj = micro_jury()
    p_mi6 = p_bivalve_micro(mj.loc["lot20_ind6"])
    p_ma6 = float(pd.read_csv(RES / "macro_prediction_ind6.csv")["p_bivalve_median"].iloc[0])
    r6 = {"individu": "lot20_ind6", "vrai": "?", "p_bivalve_micro": p_mi6, "p_bivalve_macro": p_ma6}
    for name, p in rules(p_mi6, p_ma6, seuil).items():
        r6[f"p_{name}"], r6[f"pred_{name}"] = p, label(p)
    out = pd.concat([val, pd.DataFrame([r6])], ignore_index=True)
    out.to_csv(RES / "fusion_macro_micro.csv", index=False)

    sens = sensibilite_ind6(bundle)
    sens.to_csv(RES / "fusion_sensibilite_ind6.csv", index=False)
    ver = verdict(mj, seuil, {"p": p_ma6})
    ver.to_csv(RES / "verdict_jury.csv", index=False)

    pd.set_option("display.width", 220)
    print("=== Validation sur lot20_ind1-5 (aucun n'a servi à entraîner le modèle qui le prédit) ===")
    print(val[["individu", "vrai", "p_bivalve_micro", "p_bivalve_macro"] + [f"pred_{n}" for n in REGLES]]
          .round(3).to_string(index=False))
    print("\nBien classés sur 5 :")
    for name in REGLES:
        print(f"  {name:14s} {int((val[f'pred_{name}'] == val['vrai']).sum())} / 5")
    print(f"\n=== lot20_ind6 (jury) — seuil micro {seuil} ===")
    print(f"  P(Bivalve) micro = {p_mi6:.3f} | macro = {p_ma6:.3f}")
    for name in REGLES:
        print(f"  {name:14s} P(Bivalve) = {r6[f'p_{name}']:.3f} -> {r6[f'pred_{name}']}")
    print("\nSensibilité par grossissement (NON décisionnelle) :")
    print(sens.to_string(index=False))
    print("\n=== Verdict jury ===")
    print(ver[["individu_id", "etat", "reponse", "p_bivalve_micro"]].to_string(index=False))


if __name__ == "__main__":
    main()
