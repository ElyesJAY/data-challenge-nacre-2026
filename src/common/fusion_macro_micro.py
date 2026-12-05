"""Fusion des résultats macro et micro (Bivalve / Gastéropode), sans modèle appris.

Seul lot20_ind6 (jury) a des images macro ET micro. Mais lot20_ind1-5 ont aussi les deux :
on teste donc chaque règle de fusion sur eux, dans les MÊMES conditions qu'ind6 :
  - micro : P(Bivalve) prédite avec le lot20 ENTIER mis de côté (le modèle n'a vu aucun lot20) ;
  - macro : P(Bivalve) prédite avec l'individu mis de côté (LOIO), médiane des 36 configurations
            (même agrégat que pour ind6 ; on ne choisit pas la « meilleure » configuration après coup).
Pour ind6 : micro = modèle final (predictions/micro_jury.csv), macro = médiane des 36 configurations
entraînées sur ind1-5 (results/macro_prediction_ind6.csv).

Règles fixées a priori, AUCUN poids ajusté (5 individus ne permettent pas d'en apprendre) :
  micro_seul     : P_micro
  moyenne        : (P_micro + P_macro) / 2
  micro_arbitre  : P_micro si sa confiance >= SEUIL_MICRO (celui du modèle final), sinon P_macro

ind6 n'est utilisé pour ajuster aucune étape.

Prérequis : features micro (src.micro.features_colornorm_patches), micro_jury.csv (src.micro.predict),
classify_macro et predict_macro déjà lancés.

    python -m src.common.fusion_macro_micro
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.macro.tables_macro import TAXO  # noqa: E402
from src.micro.evaluate import build_units, cross_validate, load_features  # noqa: E402

RES = config.RESULTS_DIR
MICRO_FEATURES = "vits14_colornorm_patches"   # celles du modèle final micro (train_final.py)
SEUIL_MICRO = 0.65                             # seuil de confiance du modèle final micro (train_final.py)
TRAIN = [1, 2, 3, 4, 5]


def micro_lot20_held_out() -> pd.Series:
    """P(Bivalve) micro de lot20_ind1-5, lot20 entier mis de côté (validation par lot de evaluate.py)."""
    df, X = load_features([MICRO_FEATURES])
    meta, Xu = build_units(df, X, "image", "all")
    pred, _ = cross_validate(meta, Xu, "classe", ["Bivalve", "Gasteropode"], "lot")
    pred = pred[pred["individu_id"].str.startswith("lot20_")].copy()
    pred["p_bivalve"] = [c if p == "Bivalve" else 1 - c for p, c in zip(pred["predit"], pred["confiance"])]
    pred["individu"] = pred["individu_id"].str.extract(r"ind(\d+)")[0].astype(int)
    return pred.set_index("individu")["p_bivalve"]


def macro_loio() -> pd.Series:
    p = pd.read_csv(RES / "macro_classification_predictions.csv")
    return p.groupby("individu")["p_bivalve"].median()


def ind6() -> tuple[float, float]:
    micro = pd.read_csv(config.PREDICTIONS_DIR / "micro_jury.csv").set_index("individu_id").loc["lot20_ind6"]
    p_micro = micro["classe_confiance"] if micro["classe_prediction"] == "Bivalve" else 1 - micro["classe_confiance"]
    p_macro = pd.read_csv(RES / "macro_prediction_ind6.csv")["p_bivalve_median"].iloc[0]
    return float(p_micro), float(p_macro)


def rules(p_micro: float, p_macro: float) -> dict[str, float]:
    sure = max(p_micro, 1 - p_micro) >= SEUIL_MICRO
    return {"micro_seul": p_micro, "moyenne": (p_micro + p_macro) / 2,
            "micro_arbitre": p_micro if sure else p_macro}


def label(p: float) -> str:
    return "Egalite" if abs(p - 0.5) < 1e-9 else ("Bivalve" if p > 0.5 else "Gasteropode")


def main() -> None:
    mi, ma = micro_lot20_held_out(), macro_loio()
    rows = []
    for i in TRAIN:
        r = {"individu": f"lot20_ind{i}", "vrai": TAXO.loc[i, "classe"],
             "p_bivalve_micro": mi.get(i), "p_bivalve_macro": ma.get(i)}
        for name, p in rules(r["p_bivalve_micro"], r["p_bivalve_macro"]).items():
            r[f"p_{name}"], r[f"pred_{name}"] = p, label(p)
        rows.append(r)
    val = pd.DataFrame(rows)
    p_mi6, p_ma6 = ind6()
    r6 = {"individu": "lot20_ind6", "vrai": "?", "p_bivalve_micro": p_mi6, "p_bivalve_macro": p_ma6}
    for name, p in rules(p_mi6, p_ma6).items():
        r6[f"p_{name}"], r6[f"pred_{name}"] = p, label(p)
    out = pd.concat([val, pd.DataFrame([r6])], ignore_index=True)
    out.to_csv(RES / "fusion_macro_micro.csv", index=False)

    pd.set_option("display.width", 220)
    print("=== Validation sur lot20_ind1-5 (aucun n'a servi à entraîner le modèle qui le prédit) ===")
    print(val[["individu", "vrai", "p_bivalve_micro", "p_bivalve_macro",
               "pred_micro_seul", "pred_moyenne", "pred_micro_arbitre"]].round(3).to_string(index=False))
    print("\nBien classés sur 5 :")
    for name in ("micro_seul", "moyenne", "micro_arbitre"):
        print(f"  {name:14s} {int((val[f'pred_{name}'] == val['vrai']).sum())} / 5")
    print("\n=== lot20_ind6 (jury) ===")
    print(f"  P(Bivalve) micro = {p_mi6:.3f} | macro = {p_ma6:.3f}")
    for name in ("micro_seul", "moyenne", "micro_arbitre"):
        print(f"  {name:14s} P(Bivalve) = {r6[f'p_{name}']:.3f} -> {r6[f'pred_{name}']}")
    print(f"\n-> {RES / 'fusion_macro_micro.csv'}")


if __name__ == "__main__":
    main()
