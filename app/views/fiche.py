from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.lib import data
from app.lib.theme import CHANCE, CLASSE_COLORS, IND_COLORS, IND_LABELS, MAG_COLORS, NOMS_MAG, STATUS, TEXT2
from app.lib.ui import etat_badge, header, missing, preuve, source, statut_niveau

header("Fiche d'analyse", "De l'image au verdict, avec le niveau de preuve de chaque étape.")

idx = data.micro_index()
mj = data.csv("micro_jury.csv", "predictions")
ver = data.csv("verdict_jury.csv")
if idx is None or mj is None:
    missing("Les prédictions micro", "python run_micro.py")
    st.stop()

ds = data.dataset_csv()
train_ids = sorted(idx.loc[idx["split"] == "train", "individu_id"].unique())
choix = st.radio("Coquillage", data.JURY, horizontal=True, format_func=lambda s: f"{s} (jury)")
with st.expander("… ou un coquillage d'entraînement (prédiction faite avec son lot caché)"):
    t = st.selectbox("Coquillage d'entraînement", ["—"] + train_ids)
    if t != "—":
        choix = t
ind = choix
is_jury = ind in data.JURY

# ----------------------------------------------------------------- carte d'identité
im = idx[idx["individu_id"] == ind]
nmag = im["grossissement"].value_counts().reindex(["x200", "x500", "x1500"]).fillna(0).astype(int)
macro_rows = ds[(ds["individu_id"] == ind) & (ds["dossier"] == "macro")] if ds is not None else pd.DataFrame()
c = st.columns(5)
c[0].metric("Lot", ind.split("_")[0])
c[1].metric("Jeu", "jury" if is_jury else "entraînement")
c[2].metric("Images micro", f"{len(im)}", " / ".join(f"{NOMS_MAG[m]} {n}" for m, n in nmag.items()), delta_color="off", delta_arrow="off")
c[3].metric("Images macro", f"{len(macro_rows)}",
            f"{macro_rows['angle_illumination'].nunique()} angles" if len(macro_rows) else "aucune", delta_color="off", delta_arrow="off")
c[4].metric("Netteté médiane", f"{im['nettete'].median():.0f}", "lot20 : images floues" if ind.startswith("lot20") else None,
            delta_color="off", delta_arrow="off", help="Variance du laplacien. Lot20 : ~240–420 contre ~1 000–2 400 ailleurs.")
if not is_jury:
    r0 = im.iloc[0]
    st.markdown("**Taxonomie connue :** " + " > ".join(str(r0[l]) if pd.notna(r0[l]) else "Inconnu"
                                                      for l in ["classe", "ordre", "famille", "genre", "espece"]))

# ----------------------------------------------------------------- galerie
with st.expander("📷 Photos micro (bande centrale recadrée, date retirée)", expanded=False):
    cols = st.columns(3)
    for col, mag in zip(cols, ["x200", "x500", "x1500"]):
        col.markdown(f"**{NOMS_MAG[mag]}**")
        for p in im[im["grossissement"] == mag]["cache_path"].head(3):
            if Path(p).exists():
                col.image(p, width="stretch")

st.divider()

# ----------------------------------------------------------------- 1. micro : descente
st.subheader("1 · Microstructure : descente dans l'arbre taxonomique")
sc = data.micro_scores()
if is_jury:
    r = mj.set_index("individu_id").loc[ind]
    rows = [(lv, r[f"{lv}_prediction"], r[f"{lv}_confiance"], r[f"{lv}_statut"]) for lv in ["classe", "ordre", "genre", "espece"]]
    seuil = data.micro_bundle()["seuil_confiance"] if data.micro_bundle() else 0.65
else:
    cvp = data.csv("micro_cv_predictions.csv")
    cv = cvp[(cvp["individu_id"] == ind) & (cvp["grossissement"] == "all")].set_index("niveau")
    rows = [(lv, cv.loc[lv, "predit"] if lv in cv.index else None, cv.loc[lv, "confiance"] if lv in cv.index else None,
             ("ok" if cv.loc[lv, "predit"] == cv.loc[lv, "vrai"] else "erreur") if lv in cv.index else "non évalué")
            for lv in ["classe", "ordre", "genre"]]
    seuil = 0.65
cols = st.columns(len(rows))
for col, (lv, pred, conf, statut) in zip(cols, rows):
    val = sc[(sc.niveau == lv) & (sc.grossissement == "all")] if sc is not None and lv != "espece" else None
    perf = (f"validé : {val.iloc[0].bien_classes}/{val.iloc[0].n_coquillages} en lot caché"
            if val is not None and len(val) else "**non validé** (1 lot par espèce)")
    with col.container(border=True):
        st.markdown(f"**{lv.capitalize()}**")
        if pred is None or (isinstance(pred, float) and np.isnan(pred)):
            st.markdown("—")
        else:
            grey = lv == "espece"
            st.markdown(f"<span style='font-size:1.25rem;font-weight:600;color:{TEXT2 if grey else '#191919'}'>{pred}</span>",
                        unsafe_allow_html=True)
            st.caption(f"confiance {conf:.2f}")
        st.caption(statut_niveau(statut) if is_jury else ("✅ juste" if statut == "ok" else f"❌ {statut}"))
        st.caption(perf)

# jauge P(Bivalve)
if is_jury:
    pb = r["classe_confiance"] if r["classe_prediction"] == "Bivalve" else 1 - r["classe_confiance"]
else:
    pb = cvp[(cvp.individu_id == ind) & (cvp.grossissement == "all") & (cvp.niveau == "classe")]["p_bivalve"].iloc[0]
fig = go.Figure()
fig.add_vrect(x0=1 - seuil, x1=seuil, fillcolor=STATUS["warning"], opacity=0.15, line_width=0,
              annotation_text="zone « incertain »", annotation_position="top")
fig.add_vline(x=0.5, line_dash="dot", line_color=CHANCE)
fig.add_trace(go.Scatter(x=[pb], y=[0], mode="markers+text", text=[f"{pb:.2f}"], textposition="top center",
                         marker=dict(size=18, color=CLASSE_COLORS["Bivalve"] if pb > 0.5 else CLASSE_COLORS["Gasteropode"],
                                     line=dict(color="white", width=2)),
                         hovertemplate="P(Bivalve) = %{x:.3f}<extra></extra>"))
fig.update_layout(height=150, showlegend=False, margin=dict(t=30, b=30),
                  xaxis=dict(range=[-0.04, 1.04], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1], title="← Gastéropode      P(Bivalve) moyenne des photos      Bivalve →"),
                  yaxis=dict(visible=False))
st.plotly_chart(fig, width="stretch")

# vote image par image (jury)
imgs = data.csv("micro_jury_images.csv", "dash")
if is_jury and imgs is not None:
    g = imgs[imgs["individu_id"] == ind]
    fig = go.Figure()
    for mag in ["x200", "x500", "x1500"]:
        s = g[g["grossissement"] == mag]
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(s))
        fig.add_trace(go.Scatter(x=s["p_classe_Bivalve"], y=[NOMS_MAG[mag]] * len(s), mode="markers", name=NOMS_MAG[mag],
                                 marker=dict(size=10, color=MAG_COLORS[mag], line=dict(color="white", width=1.5)),
                                 customdata=np.c_[s["zone_id"], s["nettete"].round(0)],
                                 hovertemplate="%{customdata[0]}<br>P(Bivalve) = %{x:.2f}<br>netteté %{customdata[1]}<extra></extra>"))
        if len(s):
            fig.add_trace(go.Scatter(x=[s["p_classe_Bivalve"].mean()], y=[NOMS_MAG[mag]], mode="markers", showlegend=False,
                                     marker=dict(symbol="line-ns", size=26, line=dict(width=3, color="#191919")),
                                     hovertemplate=f"moyenne {NOMS_MAG[mag]} = %{{x:.2f}}<extra></extra>"))
    fig.add_vline(x=0.5, line_dash="dot", line_color=CHANCE)
    fig.update_layout(height=230, title="Vote photo par photo (trait noir = moyenne du grossissement)",
                      xaxis=dict(range=[-0.04, 1.04], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1], title="P(Bivalve) de chaque photo"), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    if ind == "lot20_ind6":
        preuve("les grossissements se contredisent : le ×200 dit gastéropode (4 photos sur 5), le ×500 et le ×1500 "
               "disent bivalve. La moyenne (0,55) tombe dans la zone incertaine : le modèle s'abstient.")

# voisins
vo = data.csv("micro_voisins_jury.csv")
if is_jury and vo is not None:
    v = vo[vo["individu_id"] == ind]
    st.markdown("**Coquillages d'entraînement les plus ressemblants (micro)** : " + " · ".join(
        f"{x.voisin} ({x.genre if isinstance(x.genre, str) else x.ordre}, cos {x.similarite_cosinus:.3f})" for x in v.itertuples()))
    if ind.startswith("lot20"):
        st.caption("Les voisins du lot20 sont souvent du lot20 : même séance, même flou. Indice, pas preuve.")

# ----------------------------------------------------------------- 2. macro (ind6)
if ind == "lot20_ind6":
    st.divider()
    st.subheader("2 · Réflectance : à quel coquillage connu ressemble-t-il ?")
    d = data.csv("macro_prediction_ind6_distances.csv")
    if d is not None:
        fams = {"angulaire": "Profil angulaire du reflet", "dinov2": "Texture DINOv2 (≥ 90 % nacre)",
                "signature": "Signature de couleur"}
        cols = st.columns(3)
        for col, (fam, nom) in zip(cols, fams.items()):
            rr = d.set_index("famille").loc[fam]
            vals = [rr[f"dist_ind{i}"] for i in range(1, 6)]
            hors = rr["dist_plus_proche"] > rr["dist_plus_proche_max_entre_connus"]
            f2 = go.Figure(go.Bar(x=vals, y=[IND_LABELS[i] for i in range(1, 6)], orientation="h",
                                  marker_color=[IND_COLORS[i] for i in range(1, 6)],
                                  hovertemplate="%{y}<br>distance %{x:.3f}<extra></extra>"))
            f2.add_vline(x=rr["dist_plus_proche_max_entre_connus"], line_dash="dash", line_color=CHANCE,
                         annotation_text="écart max entre connus", annotation_font_color=TEXT2)
            f2.update_layout(height=260, title=nom, xaxis_title="distance à ind6 (bas = ressemble)",
                             yaxis=dict(autorange="reversed"))
            col.plotly_chart(f2, width="stretch")
            col.markdown(("⛔ **hors domaine** : ind6 est plus loin de tous que les connus entre eux" if hors
                          else f"✅ dans le domaine — plus proche : **{IND_LABELS[int(rr['plus_proche'])]}**"))
        preuve("deux familles indépendantes (reflet et texture) désignent ind5 (Haliotis). La couleur d'ind6 (bleu-vert) "
               "sort du domaine connu : cette famille ne permet pas de conclure. Les 6 coquillages macro viennent tous du "
               "lot20 : pas d'effet de lot ici.")
        preuve("ind5 et ind6 sont de grands fragments plats, les autres de petites coquilles bombées : « ressemble à ind5 » "
               "peut aussi vouloir dire « même géométrie ».", "Attention")
        source("results/macro_prediction_ind6_distances.csv")

    st.divider()
    st.subheader("3 · Fusion et verdict")
    fu = data.csv("fusion_macro_micro.csv")
    if fu is not None:
        r6 = fu[fu["individu"] == "lot20_ind6"].iloc[0]
        st.dataframe(pd.DataFrame({
            "Méthode": ["Micro seul (modèle validé)", "Macro seul (médiane des 36 configurations)", "Moyenne micro + macro",
                        "Micro arbitré par le macro"],
            "P(Bivalve)": [r6.p_bivalve_micro, r6.p_bivalve_macro, r6.p_moyenne, r6.p_micro_arbitre],
            "Fiabilité mesurée (lot20_ind1-5)": ["5/5", "1/5", "5/5 (le macro n'y change rien)", "4/5 (le macro rend faux ind1)"],
        }).round(3), hide_index=True, width="stretch")

if ver is not None and is_jury:
    rv = ver.set_index("individu_id").loc[ind]
    st.markdown(f"### Verdict : {etat_badge(rv.etat)}", unsafe_allow_html=True)
    if rv.etat == "Identifié":
        st.markdown(f"**{rv.reponse}**")
    else:
        st.markdown("**Indéterminé.** Il ressemble à Haliotis par son reflet et sa texture, et le ×200 penche gastéropode : "
                    "une piste *gastéropode*, sans preuve. Nous l'annonçons tel quel plutôt que de choisir après coup la "
                    "méthode qui donne une réponse nette.")
    source("results/verdict_jury.csv")
