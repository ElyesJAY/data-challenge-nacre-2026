"""Petits composants d'interface réutilisés par toutes les pages."""
from __future__ import annotations

import streamlit as st

from app.lib.theme import ETATS, TEXT2


def header(titre: str, message: str) -> None:
    """Titre de page + LE message à retenir (une phrase)."""
    st.title(titre)
    st.markdown(f"<p style='font-size:1.1rem;color:{TEXT2};margin-top:-0.6rem'>{message}</p>",
                unsafe_allow_html=True)


def source(*fichiers: str) -> None:
    st.caption("Source : " + " · ".join(f"`{f}`" for f in fichiers))


def missing(quoi: str, commande: str) -> None:
    st.info(f"**{quoi}** n'est pas encore calculé. Lancer depuis la racine du projet :\n\n```bash\n{commande}\n```",
            icon="⏳")


def etat_badge(etat: str) -> str:
    couleur, icone = ETATS.get(etat, ("#9c9c9c", "•"))
    return (f"<span style='background:{couleur}22;border:1px solid {couleur};border-radius:6px;"
            f"padding:2px 8px;font-weight:600;color:#191919'>{icone} {etat}</span>")


def statut_niveau(statut: str) -> str:
    return {"ok": "✅ retenu", "incertain": "⚠️ incertain (sous le seuil)",
            "non couvert": "⛔ non couvert par le modèle", "—": "— (arrêt au niveau précédent)"}.get(statut, statut)


def preuve(texte: str, nature: str = "Mesuré") -> None:
    """Encadré qui sépare la NATURE d'une affirmation : mesuré, interprétation, recommandation, attention."""
    icones = {"Mesuré": "📏", "Interprétation": "💭", "Recommandation": "🧭", "Attention": "⚠️"}
    st.markdown(f"**{icones.get(nature, '')} {nature}.** {texte}")


def kpi(col, label: str, valeur: str, aide: str = "") -> None:
    col.metric(label, valeur, help=aide or None)
