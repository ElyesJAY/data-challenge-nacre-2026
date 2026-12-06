"""Dashboard du Data Challenge Nacre 2026 — point d'entrée.

    streamlit run app/dashboard.py

Ordre de démo conseillé : Synthèse → Iridescence → Données & qualité → Microstructure →
Macro → Fusion & verdict → Fiche d'analyse → Démo → Limites & impact.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

import app.lib.theme  # noqa: E402,F401  (enregistre le gabarit Plotly)

st.set_page_config(page_title="Nacre — identification non invasive", page_icon="🐚", layout="wide")

V = ROOT / "app" / "views"
pages = {
    "Vue d'ensemble": [
        st.Page(V / "synthese.py", title="Synthèse", icon="🏠", default=True),
        st.Page(V / "lexique.py", title="Lexique", icon="📖"),
    ],
    "Données": [
        st.Page(V / "donnees.py", title="Données & qualité", icon="🧹"),
    ],
    "Analyses": [
        st.Page(V / "iridescence.py", title="Iridescence (macro)", icon="🌈"),
        st.Page(V / "microstructure.py", title="Microstructure (micro)", icon="🔬"),
        st.Page(V / "macro.py", title="Macro : ce qu'elle prouve", icon="📐"),
    ],
    "Résultats": [
        st.Page(V / "fusion.py", title="Fusion & verdict", icon="⚖️"),
        st.Page(V / "fiche.py", title="Fiche d'analyse", icon="🧾"),
        st.Page(V / "demo.py", title="Analyser des photos", icon="📤"),
    ],
    "Bilan": [
        st.Page(V / "bilan.py", title="Limites, protocole & impact", icon="🌱"),
    ],
}

with st.sidebar:
    st.markdown("### 🐚 Nacre 2026")
    st.caption("Identifier l'origine biologique de la nacre à partir d'imagerie non invasive.")
    st.caption("Un mot technique inconnu ? Voir 📖 **Lexique**.")

st.navigation(pages).run()

with st.sidebar:
    st.divider()
    st.caption("Règle suivie partout : les coquillages du jury n'ont servi à ajuster aucune étape.")
