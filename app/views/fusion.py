import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.lib import data
from app.lib.theme import CHANCE, CLASSE_COLORS, MAG_COLORS, NOMS_MAG, SERIES, STATUS, TEXT2
from app.lib.ui import etat_badge, header, missing, preuve, source

header("Fusion micro + macro, et verdict",
       "Le micro décide, le macro vérifie. Nous avons testé la fusion au lieu de la supposer utile.")

fu = data.csv("fusion_macro_micro.csv")
sens = data.csv("fusion_sensibilite_ind6.csv")
ver = data.csv("verdict_jury.csv")
if fu is None:
    missing("La fusion", "python -m src.common.fusion_macro_micro")
    st.stop()

st.markdown("""
**Pourquoi pas un modèle de fusion appris ?** Seuls les 6 coquillages du lot20 ont des images macro **et** micro,
dont 1 du jury. Apprendre des poids sur 5 coquillages reviendrait à ajuster sur le bruit. Nous avons donc fixé
**trois règles simples avant de regarder les résultats**, sans aucun paramètre appris :

| Règle | Définition |
|---|---|
| Micro seul | P(Bivalve) du micro |
| Moyenne | (P micro + P macro) / 2 |
| Micro arbitré par le macro | le micro, sauf si sa confiance est sous le seuil 0,65 ; alors le macro décide |
""")

# ----------------------------------------------------------------- validation
st.subheader("1 · Validation sur lot20_ind1 à ind5")
st.caption("Micro : prédit avec le lot20 entier caché. Macro : un individu caché à chaque tour, médiane des 36 configurations. "
           "Aucun de ces coquillages n'a servi à entraîner le modèle qui le prédit.")
val = fu[fu["individu"] != "lot20_ind6"].copy()
fig = go.Figure()
methodes = [("p_bivalve_micro", "Micro", SERIES[0]), ("p_bivalve_macro", "Macro", SERIES[1]),
            ("p_moyenne", "Moyenne", SERIES[2]), ("p_micro_arbitre", "Micro arbitré", SERIES[3])]
for k, (col, nom, couleur) in enumerate(methodes):
    fig.add_trace(go.Scatter(x=val[col], y=val["individu"], mode="markers", name=nom,
                             marker=dict(size=13, color=couleur, symbol=["circle", "diamond", "square", "triangle-up"][k],
                                         line=dict(color="white", width=1.5)),
                             hovertemplate=f"{nom}<br>%{{y}}<br>P(Bivalve) = %{{x:.2f}}<extra></extra>"))
fig.add_vline(x=0.5, line_dash="dot", line_color=CHANCE)
fig.add_vrect(x0=0.35, x1=0.65, fillcolor=STATUS["warning"], opacity=0.12, line_width=0)
labels = [f"{i} — vrai : {v}" for i, v in zip(val["individu"], val["vrai"])]
fig.update_layout(height=320, xaxis=dict(range=[-0.04, 1.04], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1], title="P(Bivalve)  (à gauche : gastéropode, à droite : bivalve)"),
                  yaxis=dict(tickvals=val["individu"], ticktext=labels, autorange="reversed"))
st.plotly_chart(fig, width="stretch")

score = {n: int((val[f"pred_{n}"] == val["vrai"]).sum()) for n in ["micro_seul", "moyenne", "micro_arbitre"]}
macro_ok = int(((val["p_bivalve_macro"] > 0.5) == (val["vrai"] == "Bivalve")).sum())
c = st.columns(4)
c[0].metric("Micro seul", f"{score['micro_seul']}/5")
c[1].metric("Macro seul", f"{macro_ok}/5", "donne P > 0,5 aux 3 gastéropodes", delta_color="off", delta_arrow="off")
c[2].metric("Moyenne", f"{score['moyenne']}/5", "le micro, sûr de lui, décide seul", delta_color="off", delta_arrow="off")
c[3].metric("Micro arbitré", f"{score['micro_arbitre']}/5", "le seul arbitrage (ind1) est faux", delta_color="off", delta_arrow="off")
preuve("quand le micro est sûr, il a déjà raison ; quand il hésite (un seul cas, ind1), le macro le fait basculer du "
       "mauvais côté. Rien ne montre que le macro puisse départager le micro.", "Interprétation")
preuve("5 coquillages, dont un seul où le micro hésite : ce test vérifie l'idée, il ne peut ni la confirmer ni "
       "l'exclure. Les règles ont été écrites après avoir vu les chiffres d'ind6 ; elles sont génériques et sans réglage.",
       "Attention")
source("results/fusion_macro_micro.csv")

st.divider()

# ----------------------------------------------------------------- ind6
st.subheader("2 · lot20_ind6 : toutes les méthodes, côte à côte")
r6 = fu[fu["individu"] == "lot20_ind6"].iloc[0]
items = []
if sens is not None:
    for s in sens.itertuples():
        if s.grossissement != "all":
            items.append((f"Micro {NOMS_MAG[s.grossissement]} seul ({s.n_images} photos) — validé {s.validation_bien_classes}",
                          s.p_bivalve_moyenne, MAG_COLORS[s.grossissement], "sensibilité"))
items += [("Micro, 15 photos — RÉPONSE DU MODÈLE", r6.p_bivalve_micro, SERIES[0], "décision"),
          ("Macro, médiane des 36 configurations (non validé)", r6.p_bivalve_macro, SERIES[1], "indice"),
          ("Fusion : moyenne", r6.p_moyenne, SERIES[2], "règle"),
          ("Fusion : micro arbitré par le macro", r6.p_micro_arbitre, SERIES[3], "règle")]
fig = go.Figure()
for nom, p, couleur, role in items:
    fig.add_trace(go.Scatter(x=[p], y=[nom], mode="markers+text", text=[f"{p:.2f}"], textposition="middle right",
                             marker=dict(size=20 if role == "décision" else 13, color=couleur,
                                         line=dict(color="#191919" if role == "décision" else "white", width=2)),
                             showlegend=False, hovertemplate=f"{nom}<br>P(Bivalve) = %{{x:.3f}}<extra>{role}</extra>"))
fig.add_vrect(x0=0.35, x1=0.65, fillcolor=STATUS["warning"], opacity=0.15, line_width=0,
              annotation_text="incertain (0,35–0,65)", annotation_position="top")
fig.add_vline(x=0.5, line_dash="dot", line_color=CHANCE)
fig.update_layout(height=380, xaxis=dict(range=[-0.04, 1.05], title="← Gastéropode            P(Bivalve)            Bivalve →"),
                  yaxis=dict(autorange="reversed"), margin=dict(l=10))
st.plotly_chart(fig, width="stretch")

preuve("le ×200, grossissement le plus fiable en validation par lot (28/28), penche gastéropode (0,17) ; le macro "
       "rapproche ind6 d'Haliotis ; les deux règles de fusion disent gastéropode, mais uniquement à cause du macro.")
preuve("choisir maintenant le ×200, ou la règle qui donne une réponse nette, reviendrait à ajuster le résultat sur le "
       "coquillage du jury. Ces lignes sont une **analyse de sensibilité**, pas une décision.", "Attention")
source("results/fusion_sensibilite_ind6.csv", "results/fusion_macro_micro.csv")

st.divider()

# ----------------------------------------------------------------- verdict
st.subheader("3 · Verdict (règle fixée a priori)")
st.markdown("- **Identifié** : le micro descend au moins jusqu'à la classe avec une confiance ≥ 0,65.\n"
            "- **Indéterminé** : confiance micro sous le seuil dès la classe.\n"
            "- **Hors domaine** : réservé à un coquillage plus éloigné de tous les connus que ceux-ci entre eux "
            "(contrôle de domaine) ; aucun coquillage du jury n'est dans ce cas en micro.\n"
            "- Le macro est rapporté comme **indice de ressemblance**, jamais comme décision.")
if ver is not None:
    t = ver[["individu_id", "etat", "reponse", "p_bivalve_micro", "indice_macro"]].copy()
    for r in t.itertuples():
        a, b, c2 = st.columns([1.1, 1.2, 4])
        a.markdown(f"**{r.individu_id}**")
        b.markdown(etat_badge(r.etat), unsafe_allow_html=True)
        c2.markdown(f"{r.reponse}" + (f"  \n<small>{r.indice_macro}</small>" if isinstance(r.indice_macro, str) and r.indice_macro else ""),
                    unsafe_allow_html=True)
    source("results/verdict_jury.csv")
