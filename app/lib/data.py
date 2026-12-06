"""Chargement (mis en cache) des fichiers utilisés par l'application : modèle, résultats de test, index des photos.

Chaque fonction renvoie None si le fichier n'existe pas : la page l'indique au lieu de planter.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import config  # noqa: E402

JURY = ["lot06_ind1", "lot14_ind1", "lot16_ind1", "lot20_ind6"]


@st.cache_data(show_spinner=False)
def csv(name: str) -> pd.DataFrame | None:
    p = config.RESULTS_DIR / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def micro_index() -> pd.DataFrame | None:
    p = config.CACHE_DIR / "micro" / "index_micro.csv"
    return pd.read_csv(p) if p.exists() else None


def micro_scores() -> pd.DataFrame | None:
    return csv("micro_scores.csv")


def score(level: str, mag: str = "all") -> pd.Series | None:
    s = micro_scores()
    if s is None:
        return None
    r = s[(s["niveau"] == level) & (s["grossissement"] == mag)]
    return r.iloc[0] if len(r) else None


@st.cache_data(show_spinner=False)
def micro_bundle():
    import joblib
    p = config.MODELS_DIR / "micro" / "micro_model.joblib"
    return joblib.load(p) if p.exists() else None
