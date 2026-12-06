"""Lexique : les termes techniques du dashboard, en mots simples."""
import streamlit as st

from app.lib.ui import header

header("Lexique", "Les mots techniques utilisés dans ce dashboard, expliqués simplement.")

TERMES = {
    "Données et validation": {
        "Lot": "Groupe de coquillages photographiés le même jour, avec le même éclairage. Il y a 13 lots dans "
               "l'entraînement. Un modèle peut reconnaître la séance photo au lieu de la nacre : c'est le piège du lot.",
        "Validation par lot caché": "Pour tester le modèle, on retire un lot entier, on entraîne sur les autres, puis "
               "on prédit les coquillages du lot retiré. On recommence pour chaque lot. C'est la situation réelle : un "
               "objet nouveau, photographié un autre jour.",
        "Un individu caché à chaque tour": "Même principe pour le macro (en anglais *leave-one-individual-out*, LOIO) : "
               "chacun des 5 coquillages macro est prédit par un modèle qui ne l'a jamais vu.",
        "Jury": "Les 4 coquillages sans étiquette à identifier. Ils n'ont servi à régler aucune étape.",
    },
    "Scores": {
        "Bien classés": "Nombre de coquillages correctement identifiés, par exemple 27/28.",
        "Score équilibré": "Moyenne des taux de réussite de chaque catégorie (en anglais *balanced accuracy*). "
               "Il ne favorise pas la catégorie la plus nombreuse. 1 = parfait ; 0,5 = hasard avec 2 catégories, "
               "0,33 avec 3.",
        "Hasard": "Le score qu'on obtiendrait en répondant au hasard. Un résultat n'a de valeur que s'il le dépasse "
               "nettement.",
        "Intervalle de confiance à 95 %": "Fourchette dans laquelle le vrai score a 95 % de chances de se trouver, "
               "compte tenu du petit nombre de lots. Plus elle est large, plus le résultat est incertain.",
        "Test de permutation (p)": "On mélange les étiquettes au hasard et on refait tout, 200 fois. p = la part des "
               "mélanges qui font aussi bien que le vrai modèle. p = 0,005 : le hasard n'y arrive presque jamais.",
        "p corrigé": "Quand on essaie 36 configurations, l'une d'elles peut sortir bonne par chance. Le p corrigé "
               "tient compte de ce nombre d'essais.",
        "Confiance et seuil 0,65": "Probabilité que le modèle donne à sa réponse. Sous 0,65, il s'abstient "
               "(« Indéterminé ») plutôt que de risquer une erreur. Le seuil a été fixé avant de voir les résultats.",
        "Matrice de confusion": "Tableau vrai × prédit : la diagonale compte les bonnes réponses, le reste les erreurs.",
    },
    "Méthodes micro": {
        "DINOv2": "Réseau de neurones de Meta, déjà entraîné sur des millions d'images, utilisé tel quel (« gelé »). "
               "Il transforme chaque photo en 768 nombres qui décrivent sa texture. Version utilisée : ViT-S/14, la plus "
               "petite.",
        "Régression logistique": "Modèle simple qui apprend, à partir des 768 nombres, à séparer les catégories. "
               "Rapide, peu gourmand, et peu sujet au surapprentissage avec peu de données.",
        "Gray world": "Correction de couleur : on ramène la moyenne rouge, vert, bleu de chaque photo à la même valeur, "
               "pour retirer la dominante d'éclairage propre à chaque séance.",
        "Vote des photos": "Chaque photo d'un coquillage donne une probabilité ; on fait la moyenne. Un coquillage "
               "a 15 à 108 photos micro.",
        "Descente taxonomique": "On identifie d'abord la classe, puis l'ordre dans cette classe, puis le genre. "
               "On s'arrête au niveau où la confiance passe sous le seuil.",
    },
    "Non supervisé (sans étiquettes)": {
        "UMAP": "Méthode qui résume les 768 nombres de chaque coquillage en 2, pour dessiner une carte. Deux points "
               "proches = deux nacres qui se ressemblent. Les axes n'ont pas de sens.",
        "KMeans": "Algorithme qui forme des groupes de coquillages ressemblants, sans connaître leurs étiquettes.",
        "ARI": "Mesure de l'accord entre les groupes trouvés sans étiquettes et les vrais groupes (*Adjusted Rand "
               "Index*). 1 = accord parfait, 0 = pas mieux que le hasard.",
    },
    "Méthodes macro": {
        "Réflectance, iridescence": "La façon dont la nacre renvoie la lumière selon l'angle d'éclairage ; "
               "l'iridescence est le changement de couleur avec l'angle.",
        "Calibration radiométrique": "Les photos fournies ont été retouchées (logiciel darktable) : leurs valeurs ne "
               "sont pas proportionnelles à la lumière réelle. On estime la courbe de retouche (méthode de "
               "Debevec-Malik) pour retrouver la vraie quantité de lumière.",
        "HDR (fusion de poses)": "Chaque angle est photographié avec plusieurs temps de pose ; on les combine pour "
               "obtenir une seule image sans zones brûlées ni bouchées.",
        "Masque de nacre": "Zone de l'image qui contient la nacre ; tout le reste (fond, support) est ignoré.",
        "Chromaticité u′v′": "Repère standard qui situe une couleur indépendamment de sa luminosité. Un point qui "
               "bouge avec l'angle = une couleur qui change.",
        "p90": "Valeur atteinte par les 10 % de pixels les plus forts (90ᵉ centile). Sert à décrire les zones les "
               "plus irisées, pas la moyenne.",
        "Hors domaine": "Coquillage plus éloigné de tous les coquillages connus que ceux-ci ne le sont entre eux : "
               "le modèle n'a rien vu de comparable.",
    },
    "Impact": {
        "CodeCarbon": "Outil qui estime l'énergie consommée par un calcul (Wh) et les émissions de CO₂ associées, "
               "selon le mix électrique du pays (ici la France).",
    },
}

for section, termes in TERMES.items():
    st.subheader(section)
    for terme, definition in termes.items():
        st.markdown(f"**{terme}** — {definition}")
