"""Bilan : limites, protocole d'acquisition recommandé, impact environnemental et social, suite du projet."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.lib import data
from app.lib.theme import CHANCE, MAG_COLORS, NOMS_MAG, SEQ_BLUE, SERIES, TEXT2
from app.lib.ui import header, preuve, source

header("Limites, protocole & impact",
       "Ce que nos résultats ne montrent pas, comment mieux photographier, et ce que coûte notre calcul.")

tab1, tab2, tab3, tab4 = st.tabs(["Limites", "Protocole d'acquisition", "Impact environnemental & social", "Suite du projet"])

# ----------------------------------------------------------------- limites
with tab1:
    lim = pd.DataFrame([
        ("Effectif", "28 coquillages d'entraînement venant de 13 lots : l'unité indépendante est le lot, pas l'image.",
         "Intervalles de confiance larges (ordre : 0,56 – 1,00)."),
        ("Ordre", "Le niveau le plus faible (15/20 bien classés). 3 ordres seulement couverts.",
         "Un ordre absent de l'entraînement est forcément mal nommé ou s'abstient."),
        ("Espèce", "Trop peu d'exemples par espèce (souvent 1 à 2 coquillages).",
         "Affichée comme exploratoire, jamais comme réponse."),
        ("Macro", "5 individus étiquetés : significativité impossible par construction (même 5/5 → p = 0,10).",
         "Le macro décrit et compare ; il ne classe pas."),
        ("ind6", "Le vote micro (0,55) reste sous le seuil de 0,65 et les grossissements se contredisent (×200 : 0,17 ; "
                 "×1500 : 0,81). Le macro le rapproche d'Haliotis, couleur hors domaine.",
         "Réponse « Indéterminé » ; aucune classe annoncée."),
        ("Domaine", "Un seul microscope, un seul studio macro, éclairage et post-traitement propres à ce jeu.",
         "Non validé sur un autre matériel : à recalibrer avant tout usage."),
        ("Lot20", "Le lot de ind6 est nettement plus flou que les autres (netteté mesurée).",
         "Les photos de test ne ressemblent pas tout à fait à celles d'entraînement."),
    ], columns=["Sujet", "Constat mesuré", "Conséquence"])
    st.table(lim.set_index("Sujet"))
    preuve("un modèle qui dit « je ne sais pas » au bon moment vaut mieux qu'un modèle qui annonce une espèce au hasard : "
           "en restauration, une mauvaise identification coûte plus cher qu'une abstention.", "Interprétation")
    perm = data.csv("micro_permutation.csv")
    if perm is not None:
        r = perm.iloc[0]
        st.caption(f"Contrôle : en mélangeant les étiquettes entre lots ({int(r.n_permutations)} fois), le hasard plafonne "
                   f"à {r.hasard_max:.2f} contre {r.score_reel:.3f} observé (p = {r.p_valeur}). Le score micro n'est pas "
                   "un artefact de lot.")

# ----------------------------------------------------------------- protocole
with tab2:
    st.markdown("Nos mesures permettent de proposer un protocole **plus léger** pour les prochaines acquisitions. "
                "Ce sont des recommandations à confirmer sur plus de coquillages.")
    l, r = st.columns(2)

    tp = data.csv("macro_temps_de_pose.csv")
    if tp is not None:
        g = tp.groupby("individu")[["poses_disponibles", "poses_necessaires"]].sum()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=[f"ind{i}" for i in g.index], y=g["poses_disponibles"], name="Poses prises",
                             marker_color=SEQ_BLUE[1], hovertemplate="%{x} : %{y} poses prises<extra></extra>"))
        fig.add_trace(go.Bar(x=[f"ind{i}" for i in g.index], y=g["poses_necessaires"], name="Poses nécessaires",
                             marker_color=SERIES[0], hovertemplate="%{x} : %{y} poses suffisent<extra></extra>"))
        tot_d, tot_n = int(g["poses_disponibles"].sum()), int(g["poses_necessaires"].sum())
        fig.update_layout(barmode="overlay", height=340, yaxis_title="poses (10 angles)",
                          title=f"Macro : {tot_n} poses auraient suffi au lieu de {tot_d} (−{1 - tot_n / tot_d:.0%})")
        l.plotly_chart(fig, width="stretch")
        l.caption("Poses nécessaires = le plus petit ensemble qui couvre toute la plage de luminosité de la nacre, "
                  "angle par angle (ind1-5).")
        source("results/macro_temps_de_pose.csv")

    red = data.csv("macro_angles_redondance.csv")
    if red is not None:
        red = red.set_index(red.columns[0])
        lab = [f"{int(float(c))}°" for c in red.columns]
        fig = go.Figure(go.Heatmap(z=red.values, x=lab, y=lab, zmin=-1, zmax=1,
                                   colorscale=[[0, "#ec4647"], [0.5, "#f2f2f2"], [1, SEQ_BLUE[5]]],
                                   colorbar=dict(title="corrélation"),
                                   hovertemplate="%{y} vs %{x}<br>corrélation %{z:.2f}<extra></extra>"))
        fig.update_layout(height=340, yaxis=dict(autorange="reversed"),
                          title="Deux angles voisins (10° d'écart) disent presque la même chose")
        r.plotly_chart(fig, width="stretch")
        adj = np.mean([red.values[k, k + 1] for k in range(len(red) - 1)])
        r.caption(f"Corrélation moyenne entre angles voisins : {adj:.2f}. Un pas de 20° perdrait peu d'information.")
        source("results/macro_angles_redondance.csv")

    sc = data.micro_scores()
    if sc is not None:
        s = sc[(sc.niveau == "classe")].set_index("grossissement").reindex(["x200", "x500", "x1500", "all"])
        fig = go.Figure(go.Bar(
            x=[NOMS_MAG[m] for m in s.index], y=s["balanced_acc"], marker_color=[MAG_COLORS[m] for m in s.index],
            error_y=dict(type="data", symmetric=False, array=s["ic95_lot_haut"] - s["balanced_acc"],
                         arrayminus=s["balanced_acc"] - s["ic95_lot_bas"], color=TEXT2, thickness=1.2),
            text=[f"{int(b)}/{int(n)}" for b, n in zip(s.bien_classes, s.n_coquillages)], textposition="inside",
            insidetextanchor="start", textfont=dict(color="white"),
            hovertemplate="%{x}<br>score équilibré %{y:.3f}<extra></extra>"))
        fig.add_hline(y=0.5, line_dash="dash", line_color=CHANCE, annotation_text="hasard")
        fig.update_layout(height=320, yaxis=dict(range=[0, 1.08], title="Score équilibré (0,5 = hasard, 1 = parfait)"),
                          title="Micro, niveau classe : le ×200 seul fait aussi bien que les trois grossissements")
        st.plotly_chart(fig, width="stretch")
        source("results/micro_scores.csv")

    st.markdown("""
| | Recommandation | Justification mesurée |
|---|---|---|
| 🔬 Micro | Prioriser le **×200** (≥ 5 zones par objet) ; garder ×500/×1500 pour l'ordre | ×200 : 28/28 en classe ; ×1500 légèrement meilleur à l'ordre (16/20) |
| 🔬 Micro | Ne plus incruster la date dans l'image ; mettre au point avant chaque zone | La date trahit la séance ; le lot20 est plus flou |
| 📷 Macro | Exporter en **RAW linéaire**, sans darktable/filmic ni balance des blancs auto | Erreur d'environ 12 % sans calibration, 2 % avec |
| 📷 Macro | **Même ouverture** pour tous les objets ; fond noir mat ; cadrage fixe | Ouverture confondue avec la classe ; support beige d'ind4 |
| 📷 Macro | Angles 0–80° par pas de 20°, en resserrant entre 40° et 60° ; ~6 poses/angle | Angles voisins corrélés ; 40–60° les plus stables ; 61 poses au lieu de 413 |
| 🗂️ Tous | Photographier **plus de lots** plutôt que plus d'images par lot | L'incertitude vient du nombre de lots indépendants |
""")
    st.caption("Les choix d'angles et de grossissement sont faits après avoir vu les résultats : ce sont des pistes "
               "de protocole, pas des résultats validés.")

# ----------------------------------------------------------------- impact
with tab3:
    en = data.csv("energie.csv")
    if en is not None:
        en = en.drop_duplicates(["partie", "etape"], keep="last")
        tot_kwh, tot_co2, tot_s = en["energie_kwh"].sum(), en["co2e_kg"].sum(), en["duree_s"].sum()
        c = st.columns(4)
        c[0].metric("Énergie, pipeline complet", f"{tot_kwh * 1000:.1f} Wh", help="Somme des étapes mesurées (CodeCarbon)")
        c[1].metric("Émissions estimées", f"{tot_co2 * 1000:.2f} g CO₂e", "mix électrique France", delta_color="off", delta_arrow="off")
        c[2].metric("Durée de calcul", f"{tot_s / 60:.1f} min", "sur un portable, sans GPU dédié", delta_color="off", delta_arrow="off")
        c[3].metric("Équivalent", f"{tot_kwh * 1000 / 10 * 60:.0f} min", "d'une ampoule LED de 10 W", delta_color="off", delta_arrow="off")
        e = en.assign(nom=en["partie"] + " · " + en["etape"]).sort_values("energie_kwh")
        fig = go.Figure(go.Bar(x=e["energie_kwh"] * 1000, y=e["nom"], orientation="h",
                               marker_color=[SERIES[0] if p == "micro" else SERIES[1] for p in e["partie"]],
                               text=[f"{v * 1000:.2f} Wh · {d:.0f} s" for v, d in zip(e["energie_kwh"], e["duree_s"])],
                               textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}<br>%{x:.3f} Wh<extra></extra>"))
        fig.update_layout(height=60 + 34 * len(e), xaxis=dict(title="énergie (Wh)", range=[0, e["energie_kwh"].max() * 1000 * 1.35]),
                          title="Où part l'énergie ? Surtout la chaîne macro (fusion des 413 poses photo)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Estimation CodeCarbon (puissance du processeur × durée, mix France). Ordre de grandeur, pas une "
                   "mesure au wattmètre. Non compté : le pré-entraînement de DINOv2 par Meta (fait une fois, réutilisé) "
                   "et la fabrication du matériel.")
        source("results/energie.csv")
    else:
        st.info("Mesures d'énergie absentes : lancer `python run_micro.py` puis `python run_macro.py`.", icon="⏳")

    st.markdown("#### Choix de sobriété")
    st.markdown("""
| Choix fait | Alternative plus lourde écartée | Pourquoi |
|---|---|---|
| DINOv2 **gelé**, petite version ViT-S (21 M paramètres) | Réentraîner un réseau (fine-tuning), ViT-L/G | 28 coquillages : réentraîner surapprendrait, et coûterait des heures de GPU |
| Caractéristiques **calculées une fois** et mises en cache | Recalculer à chaque expérience | Toutes les analyses relisent le cache (quelques secondes) |
| Régression logistique | Réseaux profonds, grandes recherches d'hyperparamètres | Interprétable, entraînée en quelques secondes |
| 200 permutations, en parallèle | 10 000 permutations | p = 0,005 suffit à conclure |
| Vignettes et cartes pré-calculées pour le dashboard | Relire les photos d'origine à chaque affichage | Le dashboard ne refait aucun calcul lourd |
""")

    st.markdown("#### Arbre des conséquences")
    st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#e6e6e6", fillcolor="#f5f7fa"];
  edge [color="#9c9c9c"];
  outil [label="Outil d'identification\\nde la nacre", fillcolor="#cce3fd"];
  d1 [label="Calcul et stockage\\n(quelques Wh par analyse)"];
  d2 [label="Acquisition : microscope,\\nstudio photo, temps humain"];
  i1 [label="Restaurateurs : identification\\nnon destructive", fillcolor="#d9f5ec"];
  i2 [label="Traçabilité des matériaux\\n(espèces protégées, ex. ormeaux)", fillcolor="#d9f5ec"];
  i3 [label="Connaissance du patrimoine\\n(objets nacrés, ateliers)", fillcolor="#d9f5ec"];
  r1 [label="Rebond : plus d'acquisitions\\n« parce que c'est facile »", fillcolor="#fde8e8"];
  r2 [label="Risque : confiance excessive\\ndans une réponse automatique", fillcolor="#fde8e8"];
  r3 [label="Risque : usage sur un autre\\nmicroscope sans recalibrage", fillcolor="#fde8e8"];
  m1 [label="Protocole allégé\\n(×200, 61 poses)"]; m2 [label="Abstention sous le seuil\\n+ preuves affichées"];
  m3 [label="Domaine de validité\\nécrit dans l'outil"];
  outil -> d1; outil -> d2; outil -> i1; outil -> i2; outil -> i3;
  outil -> r1; outil -> r2; outil -> r3;
  r1 -> m1 [style=dashed]; d2 -> m1 [style=dashed]; r2 -> m2 [style=dashed]; r3 -> m3 [style=dashed];
}""")
    st.caption("Bleu : l'outil · gris : impacts directs · vert : effets positifs attendus · rouge : effets rebonds et "
               "risques · pointillés : nos mesures d'atténuation.")
    preuve("l'impact du calcul est négligeable devant celui de l'acquisition (déplacements, matériel, temps "
           "d'experts) : la vraie sobriété est dans le protocole photo, d'où l'onglet précédent.", "Interprétation")

# ----------------------------------------------------------------- suite
with tab4:
    st.markdown("""
**Court terme (données)**
- Photographier **d'autres lots** au protocole allégé : c'est le facteur limitant de toutes nos incertitudes.
- Ajouter des individus macro (au moins 10 par classe) pour que le classement par réflectance devienne testable.
- Faire valider les cas « Indéterminé » (dont ind6) par un expert, et les réintégrer à l'entraînement.

**Moyen terme (outil)**
- Intégrer la page *Analyser des photos* dans le poste du restaurateur : dépôt de photos, réponse prudente, preuves.
- Contrôle de domaine automatique (netteté, couleur, grossissement) avant toute prédiction.
- Fiche de validité du modèle (*model card*) : données, scores par niveau, limites, date.

**Ce qu'il ne faut pas faire**
- Annoncer une espèce ; présenter le macro comme un classifieur ; utiliser l'outil sur un autre microscope sans
  recalibrer.
""")
    preuve("chaque nouveau lot réduit l'intervalle de confiance plus que n'importe quel changement de modèle.",
           "Recommandation")
