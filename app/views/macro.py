import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.lib import data
from app.lib.theme import CHANCE, IND_LABELS, SEQ_BLUE, SERIES, STATUS, TEXT, TEXT2
from app.lib.ui import header, missing, preuve, source

header("Réflectance : ce qu'elle prouve, et ce qu'elle ne prouve pas",
       "5 individus ne suffisent pas pour classer, mais suffisent pour mesurer et comparer.")

cls = data.csv("macro_classification.csv")
part = data.csv("macro_partitions.csv")
stab = data.csv("macro_stabilite.csv")
if cls is None:
    missing("Les résultats macro", "python run_macro.py")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Classifieur : au niveau du hasard", "Que capte vraiment le macro ?", "Quels descripteurs sont stables ?"])

with tab1:
    piv = cls.pivot_table(index="features", columns="modele", values="bien_classes_sur_5")
    ordre_f = ["signature", "angulaire", "texture", "irisation_sel", "dinov2_pca", "combi_iris_dino"]
    ordre_m = ["centroide", "knn_1", "logreg_L2", "svm_lin", "svm_rbf", "rf"]
    piv = piv.reindex(index=[f for f in ordre_f if f in piv.index], columns=[m for m in ordre_m if m in piv.columns])
    fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index, zmin=0, zmax=5, text=piv.values,
                               texttemplate="%{text}/5", colorscale=[[0, "#f5f7fa"], [1, SEQ_BLUE[5]]],
                               colorbar=dict(title="bien classés"),
                               hovertemplate="%{y} | %{x}<br>%{z}/5 individus bien classés<extra></extra>"))
    fig.update_layout(height=360, title="36 configurations, un individu caché à chaque tour — hasard : 2,5/5",
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    best = cls.sort_values("bien_classes_sur_5", ascending=False).iloc[0]
    c = st.columns(3)
    c[0].metric("Moyenne des 36 configurations", f"{cls['bien_classes_sur_5'].mean():.2f}/5", "hasard : 2,5/5",
                delta_color="off", delta_arrow="off")
    c[1].metric("Meilleure, choisie a posteriori", f"{best.bien_classes_sur_5}/5", best.config,
                delta_color="off", delta_arrow="off")
    c[2].metric("p de la meilleure, corrigé pour 36 essais", f"{best.p_corrige_max:.2f}", "non significatif",
                delta_color="off", delta_arrow="off")
    preuve("avec 5 individus, il n'existe que 10 façons de choisir 2 bivalves : même un 5/5 ne donnerait que p = 0,10. "
           "La significativité est **impossible par construction**.")
    preuve("ne pas mettre en avant le 4/5 : il a été vu parmi 36 essais (choix a posteriori). Un résultat négatif "
           "mesuré proprement est plus crédible qu'un 5/5 non contrôlé.", "Attention")
    source("results/macro_classification.csv")

with tab2:
    if part is not None:
        p = part.sort_values("score_moyen_toutes_configs")
        vraie = p["partition_2_individus"] == "{1,2}"
        couleurs = [STATUS["critical"] if v else (SERIES[2] if "Trochida" in s else "#c9c9c9")
                    for v, s in zip(vraie, p["signification"])]
        fig = go.Figure(go.Bar(x=p["score_moyen_toutes_configs"], y=p["signification"].str.replace("<- ", "— ", regex=False),
                               orientation="h", marker_color=couleurs,
                               text=[f"{v:.2f}" for v in p["score_moyen_toutes_configs"]], textposition="outside",
                               hovertemplate="%{y}<br>score moyen %{x:.2f}/5<extra></extra>"))
        fig.add_vline(x=2.5, line_dash="dash", line_color=CHANCE, annotation_text="hasard 2,5")
        fig.update_layout(height=420, xaxis=dict(title="individus bien classés sur 5 (moyenne des 36 configurations)", range=[0, 3.3]),
                          title="Les 10 découpages « 2 contre 3 » possibles : la vraie classe (rouge) n'arrive que 7ᵉ")
        st.plotly_chart(fig, width="stretch")
        preuve("les descripteurs macro reproduisent mieux des regroupements **par forme et par reflet** (ind4 + ind5, ou "
               "les deux Trochida ind3 + ind4, en vert : 2 configurations à 5/5) que la classe taxonomique.", "Interprétation")
        preuve("observation sur 10 partitions testées, pas une découverte : à confirmer avec plus d'individus.", "Attention")
        source("results/macro_partitions.csv")

with tab3:
    if stab is not None:
        fig = go.Figure(go.Bar(x=stab["famille"], y=stab["rapport_median"], marker_color=SERIES[0], width=0.5,
                               text=[f"{v:.2f}" for v in stab["rapport_median"]], textposition="outside",
                               customdata=stab["n_variables"], hovertemplate="%{x} (%{customdata} variables)<br>rapport médian %{y:.2f}<extra></extra>"))
        fig.add_hline(y=1, line_dash="dash", line_color=CHANCE, annotation_text="1 = pas mieux que le bruit")
        fig.update_layout(height=340, yaxis_title="variance entre individus / entre zones d'un même individu",
                          title="Stabilité des familles de descripteurs (sans étiquettes)")
        st.plotly_chart(fig, width="stretch")
        preuve("les variables les plus stables : déplacement de couleur des zones les plus irisées (7,3), saturation à 60° et 50° (4,7 et "
               "4,5), chromaticité u′ à 40° (4,2). Les angles 40–60° sont les plus stables ; 0–20° et 90° le moins. "
               "La texture est du bruit (0,51).")
        source("results/macro_stabilite.csv")
    rob = data.csv("macro_robustesse_ind6.csv")
    if rob is not None:
        st.markdown("**Robustesse : tout refaire sans la série 90° (la moins fiable) ne change aucune conclusion.**")
        st.dataframe(rob.rename(columns={rob.columns[0]: "indicateur"}), hide_index=True, width="stretch")
        source("results/macro_robustesse_ind6.csv")
