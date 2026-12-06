"""MEG APP : identifier l'origine biologique d'une nacre à partir de photos microscope.

    streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

import app.lib.theme  # noqa: E402,F401
from app.lib.ui import style  # noqa: E402

A = ROOT / "app" / "assets"
st.set_page_config(page_title="MEG APP", page_icon=str(A / "icone.svg"), layout="wide")
st.logo(str(A / "logo.svg"), size="large")
style()

V = ROOT / "app" / "views"
pages = {
    "": [
        st.Page(V / "accueil.py", title="Accueil", icon=":material/home:", default=True),
        st.Page(V / "application.py", title="Application", icon=":material/biotech:"),
        st.Page(V / "resultats.py", title="Résultats", icon=":material/insights:"),
    ],
    "À propos": [
        st.Page(V / "comment.py", title="Comment ça marche", icon=":material/settings_suggest:"),
        st.Page(V / "lire.py", title="Lire les résultats", icon=":material/menu_book:"),
        st.Page(V / "protocole.py", title="Bien photographier", icon=":material/photo_camera:"),
        st.Page(V / "lexique.py", title="Lexique", icon=":material/translate:"),
    ],
}

st.navigation(pages, position="top").run()
