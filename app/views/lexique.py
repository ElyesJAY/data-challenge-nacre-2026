"""Lexique : les mots de l'application, en une phrase."""
import streamlit as st

from app.lib.ui import header

header("Lexique", "Les mots de l'application, en une phrase.")

TERMES = [
    ("Microstructure", "L'empilement des tablettes minérales de la nacre, visible seulement au microscope."),
    ("Classe, ordre, genre", "Les niveaux de classification d'un coquillage, du plus général au plus précis."),
    ("Grossissement", "Le zoom du microscope : ×200, ×500 ou ×1500."),
    ("Collection de référence", "Les coquillages d'espèce connue auxquels l'objet est comparé."),
    ("Confiance", "À quel point le modèle est sûr de sa réponse pour cet objet, de 0 à 100 %."),
    ("Seuil", "La confiance minimale (65 %) pour retenir un niveau."),
    ("Fiabilité", "Le taux de bonnes réponses mesuré lors des tests, sur des coquillages jamais vus."),
    ("Vote des photos", "La réponse est la moyenne des avis de toutes les photos de l'objet."),
    ("Ressemblance", "La proximité de deux microstructures, de 0 (rien à voir) à 1 (identiques)."),
    ("Hors domaine", "L'objet ne ressemble à aucun coquillage de la collection de référence."),
    ("Matrice de confusion", "Le tableau des réponses du modèle lors des tests : bonnes réponses et erreurs."),
]

l, r = st.columns(2, gap="large")
for k, (terme, definition) in enumerate(TERMES):
    (l if k % 2 == 0 else r).html(f"<div class='meg-terme'><b>{terme}</b><br><span>{definition}</span></div>")
