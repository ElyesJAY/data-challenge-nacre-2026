"""Construit les tables de caractéristiques (une ligne par individu x bloc) par famille.

Utilisé par l'analyse des caractéristiques (Phase 4) et la classification (Phase 5).
Les blocs ('b0'..'b3') sont 4 zones spatiales d'une même coquille ; 'tout' = masque entier.

Familles :
  signature  : par angle -> luminance RELATIVE (ln Y - max sur les angles ; on écarte la luminance
               absolue, qui dépend de la géométrie et de la distance), saturation p90, part colorée,
               chromaticité moyenne u', v'.  10 angles x 5 = 50 variables.
  angulaire  : 11 descripteurs pixel par pixel résumés.
  texture    : LBP (10) + GLCM (4), moyennés sur les angles.
  dinov2     : moyenne des embeddings des imagettes (384).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

F = config.FEATURES_DIR
SIG_COLS = ["lnY_rel", "sat_p90", "frac_colore", "u_moy", "v_moy"]


def signature_table(angles: list[int] | None = None) -> pd.DataFrame:
    s = pd.read_csv(F / "macro_signature_angle.csv")
    if angles is not None:
        s = s[s["angle"].isin(angles)]
    s["lnY_rel"] = s["lnY_med"] - s.groupby(["individu", "bloc"])["lnY_med"].transform("max")
    wide = s.pivot_table(index=["individu", "bloc"], columns="angle", values=SIG_COLS)
    wide.columns = [f"{c}_{int(a):02d}" for c, a in wide.columns]
    return wide


def angular_table() -> pd.DataFrame:
    a = pd.read_csv(F / "macro_angulaire.csv").set_index(["individu", "bloc"])
    return a.drop(columns=["n_pixels"])


def texture_table() -> pd.DataFrame:
    t = pd.read_csv(F / "macro_texture.csv")
    return t.drop(columns=["angle"]).groupby(["individu", "bloc"]).mean()


def dinov2_table(angles: list[int] | None = None) -> pd.DataFrame:
    z = np.load(F / "macro_dinov2_patches.npz", allow_pickle=True)
    meta = pd.DataFrame({k: z[k] for k in ["individu", "angle", "bloc"]})
    X = z["X"]
    if angles is not None:
        keep = meta["angle"].isin(angles).values
        X, meta = X[keep], meta[keep]
    df = pd.DataFrame(X, index=pd.MultiIndex.from_frame(meta[["individu", "bloc"]]))
    blocs = df.groupby(level=["individu", "bloc"]).mean()
    tout = df.groupby(level="individu").mean()
    tout.index = pd.MultiIndex.from_tuples([(i, "tout") for i in tout.index], names=["individu", "bloc"])
    out = pd.concat([blocs, tout]).sort_index()
    out.columns = [f"dino_{c}" for c in out.columns]
    return out


def all_tables(angles: list[int] | None = None) -> dict[str, pd.DataFrame]:
    tabs = {"signature": signature_table(angles), "angulaire": angular_table(),
            "texture": texture_table(), "dinov2": dinov2_table(angles)}
    return {k: v.astype(float) for k, v in tabs.items()}


TAXO = pd.DataFrame({
    "individu": [1, 2, 3, 4, 5],
    "classe": ["Bivalve", "Bivalve", "Gasteropode", "Gasteropode", "Gasteropode"],
    "ordre": ["Ostreida", "Pectinida", "Trochida", "Trochida", "Lepetellida"],
    "genre": ["Inconnu", "Anomia", "Monodonta", "Calliostoma", "Haliotis"],
}).set_index("individu")
