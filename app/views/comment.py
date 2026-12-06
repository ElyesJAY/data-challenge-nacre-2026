"""Comment ça marche : de la photo à la réponse, expliqué simplement."""
import streamlit as st

from app.lib.ui import carte, grille, header

header("Comment ça marche", "De la photo au microscope à la réponse, en quatre étapes.")

st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.3;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#e4e0ea", fillcolor="#ffffff",
        fontcolor="#1b2b3a", margin="0.18,0.1"];
  edge [color="#9aa6b2", arrowsize=0.7];
  p1 [label="Photos microscope\\nd'un même objet", fillcolor="#dcf1f3"];
  p2 [label="Nettoyage"]; p3 [label="Description\\nde la texture"]; p4 [label="Comparaison\\naux références"];
  p5 [label="Vote\\ndes photos"]; p6 [label="Réponse prudente\\nclasse › ordre › genre", fillcolor="#fbe6ee"];
  p1->p2->p3->p4->p5->p6
}""")

grille([
    carte("<span class='meg-num'>1</span>", "Nettoyer chaque photo",
          "La date et l'échelle incrustées sont retirées. La couleur est corrigée pour effacer la dominante "
          "d'éclairage propre à chaque séance photo."),
    carte("<span class='meg-num'>2</span>", "Décrire la texture",
          "Un modèle de vision généraliste (**DINOv2**), utilisé tel quel, résume la texture de chaque photo "
          "en une « empreinte » de 768 nombres."),
    carte("<span class='meg-num'>3</span>", "Comparer aux références",
          "Un modèle simple, entraîné sur la collection de référence, donne pour chaque photo une probabilité "
          "par famille de coquillages."),
    carte("<span class='meg-num'>4</span>", "Voter et descendre prudemment",
          "Les photos votent ensemble. Classe, puis ordre, puis genre : on s'arrête dès que la confiance passe "
          "sous **65 %**."),
], colonnes=4)

st.markdown("#### Pourquoi faire confiance à la réponse ?")
grille([
    carte("🧪", "Testé dans des conditions réelles",
          "Chaque séance photo de la collection a été mise de côté à tour de rôle : le modèle, entraîné sans elle, "
          "devait reconnaître ses coquillages, comme un objet nouveau photographié un autre jour."),
    carte("🛑", "Il sait dire « je ne sais pas »",
          "Sous le seuil de confiance, il répond « Indéterminé ». Si l'objet ne ressemble à aucune référence, "
          "il répond « Hors domaine »."),
])
