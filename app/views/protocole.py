"""Bien photographier : consignes de prise de vue pour une réponse fiable."""
import streamlit as st

from app.lib.ui import carte, grille, header

header("Bien photographier", "Quelques consignes simples pour obtenir une réponse fiable.")

st.markdown("#### Au microscope")
grille([
    carte("🧩", "Au moins 5 zones différentes", "Chaque photo vote : plusieurs zones rendent la réponse plus sûre."),
    carte("🔬", "De préférence au ×200", "Le grossissement le plus fiable : 28 coquillages sur 28 bien reconnus "
                                        "à la classe lors des tests."),
    carte("➕", "Quelques ×1500 pour l'ordre", "Un peu plus précis pour distinguer les ordres."),
    carte("🎯", "Mise au point à chaque photo", "Les photos floues font baisser la fiabilité."),
    carte("💾", "Fichiers d'origine (TIFF)", "La date et l'échelle incrustées sont retirées automatiquement."),
    carte("☀️", "Pas de reflet saturé", "Dans les zones blanches, la texture n'est plus visible."),
], colonnes=3)

with st.expander("En studio : photos sous plusieurs angles d'éclairage (pour enrichir la collection)"):
    grille([
        carte("🎞️", "RAW, sans retouche automatique", "Les retouches et la balance des blancs automatique faussent "
                                                     "les mesures de couleur."),
        carte("⚙️", "Mêmes réglages pour tous les objets", "Même ouverture, fond noir mat, cadrage fixe."),
        carte("📐", "Angles de 0° à 80° par pas de 20°", "En resserrant entre 40° et 60°, environ 6 poses par angle."),
    ])

st.caption("Consignes établies à partir de la collection de référence ; elles seront affinées avec davantage "
           "de coquillages.")
