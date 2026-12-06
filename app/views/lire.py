"""Lire les résultats : comment interpréter chaque onglet de la page Résultats."""
import streamlit as st

from app.lib.ui import carte, grille, header

header("Lire les résultats", "Ce qu'il faut regarder dans chaque onglet, et ce qu'il faut en conclure.")

st.markdown("#### L'essentiel en trois questions")
grille([
    carte("1️⃣", "Quelle est la réponse ?", "La carte en haut de l'onglet **Résultat** : Identifié, Indéterminé ou "
                                          "Hors domaine, et jusqu'à quel niveau."),
    carte("2️⃣", "Est-elle solide ?", "Une **confiance** nettement au-dessus du seuil, des votes **groupés** dans "
                                    "l'histogramme, des photos **nettes**."),
    carte("3️⃣", "Que faire ensuite ?", "Suivre le conseil « Que faire ? » : conclure, ajouter des photos, ou "
                                      "demander l'avis d'un spécialiste."),
])

t1, t2, t3, t4 = st.tabs(["🎯 Résultat", "📊 Dashboard", "📶 Histogramme", "🧮 Matrice de confusion"])

with t1:
    grille([
        carte("✅", "Identifié", "Réponse fiable au niveau indiqué. Le niveau suivant peut rester incertain."),
        carte("⚠️", "Indéterminé", "Le modèle hésite dès la classe. Ajouter des photos nettes, d'autres zones, "
                                  "au ×200, puis relancer."),
        carte("⛔", "Hors domaine", "L'objet ne ressemble à aucune référence : autre microscope, imitation, ou "
                                   "famille inconnue de l'application."),
    ])
    grille([
        carte("📈", "Confiance", "À quel point le modèle est sûr **pour cet objet** (moyenne des votes des photos). "
                                "Un niveau est retenu à partir de **65 %**."),
        carte("🏅", "Fiabilité", "Combien de fois le modèle a eu raison **lors des tests**, à ce niveau. Elle ne "
                                "dépend pas de votre objet."),
        carte("🔎", "Espèce", "Affichée à titre **indicatif** : trop peu d'exemples par espèce pour la valider."),
    ])
    st.markdown("**Coquillages ressemblants** : les références dont la microstructure est la plus proche. Plusieurs "
                "références du même genre en tête renforcent la réponse ; des genres très différents invitent à la "
                "prudence.")

with t2:
    grille([
        carte("📷", "Photos par grossissement", "Le **×200** est le plus fiable. Une analyse sans ×200 est moins sûre."),
        carte("🎯", "Netteté de vos photos", "La bande bleue montre la netteté des photos de référence. Un point "
                                            "**à gauche** de la bande = photo plus floue : à refaire si possible."),
        carte("🗺️", "Carte de ressemblance", "Chaque point est un coquillage de référence, coloré par ordre. "
                                            "L'**étoile** (votre objet) proche d'un groupe = microstructure proche "
                                            "de cet ordre. Les axes n'ont pas de signification."),
        carte("📋", "Photo par photo", "Repérer les photos qui votent **à contre-courant** : souvent floues, "
                                      "saturées ou prises sur une zone abîmée."),
    ], colonnes=2)

with t3:
    grille([
        carte("💪", "Votes groupés au-dessus du seuil", "La plupart des photos sont d'accord : réponse **solide**."),
        carte("🤔", "Votes dispersés", "Les photos ne sont pas d'accord : **hésitation**. Plus de photos nettes "
                                      "aident à trancher."),
        carte("🛑", "Moyenne sous le seuil", "Pas de réponse à ce niveau : le modèle s'arrête au niveau précédent."),
    ])
    st.markdown("Les couleurs indiquent le grossissement : si un grossissement vote différemment des autres, "
                "vérifier la qualité de ces photos.")

with t4:
    grille([
        carte("↔️", "Lignes et colonnes", "Ligne = vraie famille du coquillage testé ; colonne = réponse du modèle."),
        carte("↘️", "Diagonale", "Les bonnes réponses. Hors diagonale : les erreurs commises lors des tests."),
        carte("🟨", "Colonne encadrée", "Votre réponse : « a raison N fois sur M » dit combien de fois cette "
                                       "réponse était juste lors des tests."),
    ])
    st.markdown("Ces chiffres viennent de coquillages que le modèle **n'avait jamais vus** : c'est la meilleure "
                "estimation de sa fiabilité sur un objet nouveau.")
