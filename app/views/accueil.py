"""Accueil : présentation de MEG APP et tutoriel."""
from pathlib import Path

import streamlit as st

from app.lib import data
from app.lib.ui import carte, grille, hero

hero("Identification de la nacre", "MEG APP", "La nacre, identifiée au microscope.",
     "Déposez quelques **photos au microscope** d'un objet : MEG APP indique de quel coquillage vient sa nacre, "
     "du plus général au plus précis, et dit quand elle n'est pas sûre.",
     ["🔬 Sans prélèvement", "🧭 Réponse prudente", "📏 Fiabilité mesurée"])

PROFILS = ["Restaurateur·rice", "Chercheur·se", "Autre"]
c1, c2, c3 = st.columns([1.3, 1, 1], vertical_alignment="bottom")
with c1:
    st.session_state["profil"] = st.segmented_control(
        "Vous êtes", PROFILS, default=st.session_state.get("profil", PROFILS[0]), required=True)
if c2.button("Analyser mes photos", type="primary", icon=":material/upload:", width="stretch"):
    st.session_state["source"] = "Mes photos"
    st.switch_page("views/application.py")
idx = data.micro_index()
if idx is not None and Path(idx["cache_path"].iloc[0]).exists():
    if c3.button("Essayer avec un exemple", icon=":material/play_circle:", width="stretch"):
        st.session_state["source"] = "Un exemple"
        st.switch_page("views/application.py")

st.write("")
tab1, tab2 = st.tabs(["Présentation", "Tutoriel"])

with tab1:
    st.markdown("#### Ce que fait MEG APP")
    grille([
        carte("🔬", "Elle observe", "La **microstructure** de la nacre : l'empilement des tablettes minérales, "
                                   "invisible à l'œil nu, propre à chaque famille de coquillages."),
        carte("🗂️", "Elle compare", "Chaque photo est comparée à une **collection de référence** de coquillages "
                                   "dont l'espèce est connue."),
        carte("🧭", "Elle répond prudemment", "Classe, puis ordre, puis genre : elle **s'arrête** là où elle n'est "
                                             "plus assez sûre, et le dit."),
    ])

    st.markdown("#### Trois réponses possibles")
    grille([
        carte("✅", "Identifié", "La nacre est reconnue, au moins jusqu'à la classe (bivalve ou gastéropode)."),
        carte("⚠️", "Indéterminé", "Le modèle hésite : il préfère ne pas répondre plutôt que de se tromper."),
        carte("⛔", "Hors domaine", "Les photos ne ressemblent à aucun coquillage connu : pas de réponse possible."),
    ])

    if data.micro_scores() is not None:
        st.markdown("#### Fiabilité mesurée")
        c = st.columns(3)
        for col, (lv, nom) in zip(c, [("classe", "Classe"), ("ordre", "Ordre"), ("genre", "Genre")]):
            s = data.score(lv)
            col.metric(nom, f"{s.bien_classes}/{s.n_coquillages}", "coquillages bien reconnus", delta_color="off",
                       delta_arrow="off")
        st.caption("Testé sur des coquillages photographiés lors de séances que le modèle n'avait jamais vues : "
                   "la situation réelle d'un objet nouveau.")

    bundle = data.micro_bundle()
    if bundle is not None:
        with st.expander("Familles de coquillages connues de MEG APP"):
            cl = bundle["niveaux"]
            st.markdown(f"**Classes :** {', '.join(cl['classe']['classes'])}  \n"
                        f"**Ordres :** {', '.join(cl['ordre']['classes'])}  \n"
                        f"**Genres :** {', '.join(cl['genre']['classes'])}")
            st.caption("Une nacre d'une autre famille ne peut pas être reconnue : MEG APP le signale "
                       "(« Hors domaine » ou « Indéterminé »).")

with tab2:
    st.markdown("#### Analyser un objet en 4 étapes")
    grille([
        carte("<span class='meg-num'>1</span>", "Photographier",
              "Au microscope, **au moins 5 zones différentes** de la nacre, de préférence au **×200**. "
              "Photos nettes, sans reflet saturé."),
        carte("<span class='meg-num'>2</span>", "Déposer",
              "Page **Application** : déposez toutes les photos **d'un même objet** (TIFF, PNG ou JPEG)."),
        carte("<span class='meg-num'>3</span>", "Analyser",
              "Cliquez sur **Lancer l'analyse**. Chaque photo est examinée, puis toutes votent ensemble."),
        carte("<span class='meg-num'>4</span>", "Lire le résultat",
              "Page **Résultats** : la réponse, sa fiabilité et les coquillages de référence les plus proches."),
    ])

    st.markdown("#### Les 4 onglets de la page Résultats")
    grille([
        carte("🎯", "Résultat", "La réponse en une phrase, niveau par niveau, et la fiche à télécharger."),
        carte("📊", "Dashboard", "Les photos utilisées, leur qualité, et la place de l'objet parmi les références."),
        carte("📶", "Histogramme", "Comment les photos ont voté : groupées = solide, dispersées = hésitation."),
        carte("🧮", "Matrice de confusion", "Lors des tests, combien de fois le modèle avait raison avec cette réponse."),
    ], colonnes=4)
    st.page_link("views/lire.py", label="Guide détaillé : lire les résultats", icon=":material/menu_book:")

    st.markdown("#### Bon à savoir")
    grille([
        carte("🔒", "Vos photos restent chez vous", "Elles sont analysées sur l'ordinateur où tourne l'application."),
        carte("🤝", "Une aide à la décision", "Pas un verdict : en cas d'enjeu (expertise, restitution), "
                                             "faites confirmer par un spécialiste."),
        carte("🔭", "Un seul microscope de référence", "Des photos d'un autre appareil peuvent être moins fiables : "
                                                      "l'application le signale."),
    ])
