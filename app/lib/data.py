"""Chargement (mis en cache) de tous les fichiers produits par les pipelines.

Le dashboard ne recalcule rien : il lit results/, predictions/, cache/ et features/.
Chaque fonction renvoie None si le fichier n'existe pas encore : la page affiche alors
la commande à lancer au lieu de planter.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import config  # noqa: E402

RES = config.RESULTS_DIR
PRED = config.PREDICTIONS_DIR
CACHE = config.CACHE_DIR
DASH = CACHE / "dashboard"
JURY = ["lot06_ind1", "lot14_ind1", "lot16_ind1", "lot20_ind6"]
LEVELS = ["classe", "ordre", "genre"]


def _csv(path: Path, **kw) -> pd.DataFrame | None:
    return pd.read_csv(path, **kw) if path.exists() else None


@st.cache_data(show_spinner=False)
def csv(name: str, where: str = "results", **kw) -> pd.DataFrame | None:
    base = {"results": RES, "predictions": PRED, "cache": CACHE, "dash": DASH,
            "macro": CACHE / "macro"}[where]
    return _csv(base / name, **kw)


# ----------------------------------------------------------------- micro
@st.cache_data(show_spinner=False)
def micro_index() -> pd.DataFrame | None:
    return _csv(CACHE / "micro" / "index_micro.csv")


@st.cache_data(show_spinner=False)
def dataset_csv() -> pd.DataFrame | None:
    """Les deux CSV du jeu de données (entraînement + jury), une ligne par image."""
    if not config.TRAIN_CSV.exists():
        return None
    tr = pd.read_csv(config.TRAIN_CSV).assign(jeu="entraînement")
    te = pd.read_csv(config.TEST_CSV).assign(jeu="jury")
    df = pd.concat([tr, te], ignore_index=True)
    df["individu_id"] = [f"lot{int(l):02d}_ind{i}" for l, i in zip(df["lot"], df["individu"])]
    return df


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


@st.cache_data(show_spinner=False)
def micro_features() -> tuple[pd.DataFrame, np.ndarray] | None:
    idx = micro_index()
    f = config.FEATURES_DIR / "micro_vits14_colornorm_patches.npz"
    if idx is None or not f.exists():
        return None
    d = np.load(f, allow_pickle=True)
    return idx, d["X"]


# ----------------------------------------------------------------- macro
def macro_hdr_dir() -> Path:
    return CACHE / "macro" / "hdr"


def has_macro_cache() -> bool:
    return (CACHE / "macro" / "hdr").exists() and any((CACHE / "macro" / "hdr").glob("*.npz"))


def thumb_path(ind: int, angle: int) -> Path:
    return DASH / "macro" / f"ind{ind}_a{angle:02d}.png"


def figure(name: str) -> Path | None:
    for p in [RES / "figures" / name, RES / "figures" / "macro" / name]:
        if p.exists():
            return p
    return None
