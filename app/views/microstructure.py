import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.lib import data
from app.lib.theme import CHANCE, CLASSE_COLORS, MAG_COLORS, NOMS_MAG, NOMS_NIVEAUX, ORDRE_COLORS, SEQ_BLUE, SERIES, TEXT, TEXT2
from app.lib.ui import header, missing, preuve, source

header("Microstructure : la preuve de classification",
       "DINOv2 gelé + un classifieur linéaire par niveau, testés sur des lots entiers jamais vus.")

sc = data.micro_scores()
cvp = data.csv("micro_cv_predictions.csv")
if sc is None or cvp is None:
    missing("Les analyses micro", "python run_micro.py")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Jusqu'à quel niveau ?", "Quel grossissement ?", "Où se trompe-t-il ?",
                                        "Confiance ≠ fiabilité", "Sans étiquettes"])

# ----------------------------------------------------------------- 1. niveaux
with tab1:
    s = sc[sc["grossissement"] == "all"].set_index("niveau").loc[["classe", "ordre", "genre"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[NOMS_NIVEAUX[l] for l in s.index], y=s["balanced_acc"], marker_color=SERIES[0], width=0.5,
                         error_y=dict(type="data", symmetric=False, array=s["ic95_lot_haut"] - s["balanced_acc"],
                                      arrayminus=s["balanced_acc"] - s["ic95_lot_bas"], color=TEXT2, thickness=1.2),
                         text=[f"{r.bien_classes}/{r.n_coquillages}" for r in s.itertuples()], textposition="inside",
                         insidetextanchor="start", textfont=dict(color="white"), name="Modèle retenu",
                         customdata=np.c_[s["ic95_lot_bas"], s["ic95_lot_haut"], s["n_lots"]],
                         hovertemplate="%{x}<br>score équilibré %{y:.2f}<br>intervalle de confiance 95 % %{customdata[0]:.2f}–%{customdata[1]:.2f}"
                                       "<br>%{customdata[2]} lots<extra></extra>"))
    for i, h in enumerate(s["hasard"]):
        fig.add_shape(type="line", x0=i - 0.3, x1=i + 0.3, y0=h, y1=h, line=dict(color=CHANCE, dash="dash", width=2))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=CHANCE, dash="dash"), name="Hasard"))
    fig.update_layout(height=380, yaxis=dict(range=[0, 1.05], title="Score équilibré (0,5 = hasard, 1 = parfait)"),
                      title="Classe, ordre, genre : sur des lots jamais vus")
    st.plotly_chart(fig, width="stretch")
    st.markdown("""
- **Classe** : Bivalve / Gastéropode. **Ordre** : Lepetellida, Pteriida, Trochida. **Genre** : Haliotis, Pinctada.
  Une catégorie n'est apprise que si elle compte **≥ 3 coquillages répartis sur ≥ 2 lots**.
- **Espèce** : non testable honnêtement : chaque espèce n'existe que dans **un seul lot**.
- **Intervalle de confiance à 95 % calculé par lot** (13 unités indépendantes) et non par coquillage : la classe est liée au lot (tous les lots
  sauf le lot20 ne contiennent qu'une seule classe).""")
    res = data.csv("micro_resultats.csv")
    if res is not None and (res["cv"] == "individu").any():
        last = res.drop_duplicates(["features", "unite", "grossissement", "cv", "niveau"], keep="last")
        a = last[(last.features == "vits14_colornorm_patches") & (last.grossissement == "all") & (last.unite == "image")]
        piv = a.pivot_table(index="niveau", columns="cv", values="balanced_acc").reindex(["classe", "ordre", "genre", "espece"])
        fig = go.Figure()
        for cvn, nom, coul in [("lot", "Test par lot caché (honnête)", SERIES[0]), ("individu", "Test par coquillage caché (trop optimiste)", SERIES[1])]:
            if cvn in piv:
                fig.add_trace(go.Bar(x=[NOMS_NIVEAUX[l] for l in piv.index], y=piv[cvn], name=nom, marker_color=coul,
                                     hovertemplate="%{x}<br>%{y:.2f}<extra>" + nom + "</extra>"))
        fig.update_layout(height=320, barmode="group", yaxis=dict(range=[0, 1.05], title="Score équilibré (0,5 = hasard, 1 = parfait)"),
                          title="Le piège du lot : sans cacher le lot entier, les scores sont surestimés")
        st.plotly_chart(fig, width="stretch")
        preuve("cacher un seul coquillage laisse ses voisins de séance dans l'entraînement : le modèle reconnaît alors "
               "l'éclairage du jour plutôt que la nacre. L'espèce « réussit » ainsi à 100 %, ce qui est un artefact.",
               "Interprétation")
    perm = data.csv("micro_permutation.csv")
    if perm is not None:
        p = perm.iloc[0]
        preuve(f"test de permutation par lot (les classes sont mélangées lot par lot, {p.n_permutations} fois) : "
               f"hasard médian {p.hasard_mediane:.2f}, meilleur tirage {p.hasard_max:.2f}, score réel {p.score_reel:.2f} → "
               f"p = {p.p_valeur:.3f}.")
    source("results/micro_scores.csv", "results/micro_permutation.csv", "results/micro_resultats.csv")

# ----------------------------------------------------------------- 2. grossissements
with tab2:
    fig = go.Figure()
    for mag in ["x200", "x500", "x1500", "all"]:
        s = sc[sc["grossissement"] == mag].set_index("niveau").loc[["classe", "ordre", "genre"]]
        fig.add_trace(go.Bar(x=[NOMS_NIVEAUX[l] for l in s.index], y=s["balanced_acc"], name=NOMS_MAG[mag],
                             marker_color=MAG_COLORS[mag], text=[f"{r.bien_classes}/{r.n_coquillages}" for r in s.itertuples()],
                             textposition="inside", insidetextanchor="start", textfont=dict(color="white", size=11),
                             hovertemplate="%{x} — " + NOMS_MAG[mag] + "<br>score équilibré %{y:.2f}<extra></extra>"))
    fig.update_layout(height=400, barmode="group", yaxis=dict(range=[0, 1.05], title="Score équilibré (0,5 = hasard, 1 = parfait)"),
                      title="Le ×200 seul suffit pour la classe et le genre")
    st.plotly_chart(fig, width="stretch")
    preuve("×200 seul : 28/28 à la classe ; ×500 : 24/28 ; ×1500 : 23/28. Pour l'ordre, ×1500 aide un peu (16/20). "
           "La vue large capte l'organisation des tablettes ; les vues fines sont plus sensibles au flou.")
    preuve("conséquence pratique : en atelier, une seule photo ×200 par zone donne déjà l'essentiel — moins "
           "d'acquisitions, moins de calcul.", "Recommandation")
    source("results/micro_scores.csv")

# ----------------------------------------------------------------- 3. confusions
with tab3:
    cols = st.columns(3)
    for col, lv in zip(cols, ["classe", "ordre", "genre"]):
        p = cvp[(cvp.grossissement == "all") & (cvp.niveau == lv)]
        cats = sorted(p["vrai"].unique())
        m = pd.crosstab(p["vrai"], p["predit"]).reindex(index=cats, columns=cats, fill_value=0)
        fig = go.Figure(go.Heatmap(z=m.values, x=cats, y=cats, colorscale=[[0, "#f5f7fa"], [1, SEQ_BLUE[5]]], showscale=False,
                                   text=m.values, texttemplate="%{text}", hovertemplate="vrai %{y}<br>prédit %{x}<br>%{z} coquillages<extra></extra>"))
        fig.update_layout(height=320, title=NOMS_NIVEAUX[lv], xaxis_title="Prédit", yaxis=dict(title="Vrai", autorange="reversed"))
        col.plotly_chart(fig, width="stretch")
    err = cvp[(cvp.grossissement == "all") & (cvp.vrai != cvp.predit)][["niveau", "individu_id", "vrai", "predit", "confiance"]]
    st.markdown("**Toutes les erreurs** (lot caché)")
    st.dataframe(err, hide_index=True, width="stretch")
    preuve("les 3 Pinctada du lot04 sont prédits Trochida quand le lot04 est caché : il ne reste alors qu'un seul lot de "
           "Pteriida (le 09) pour apprendre. Les Trochida du lot20 (ind3, ind4) sont prédits Lepetellida, l'ordre "
           "d'Haliotis, avec 0,89 et 0,91 de confiance : limite du modèle ou étiquette à vérifier.", "Interprétation")
    source("results/micro_cv_predictions.csv")

# ----------------------------------------------------------------- 4. calibration
with tab4:
    p = cvp[cvp.grossissement == "all"].copy()
    p["juste"] = np.where(p["vrai"] == p["predit"], "juste", "faux")
    fig = go.Figure()
    for k, (j, coul, sym) in enumerate([("juste", SERIES[0], "circle"), ("faux", SERIES[7], "x")]):
        s = p[p["juste"] == j]
        y = s["niveau"].map({"classe": 0, "ordre": 1, "genre": 2}) + np.random.default_rng(k).uniform(-0.15, 0.15, len(s))
        fig.add_trace(go.Scatter(x=s["confiance"], y=y, mode="markers", name=f"Coquillage {j}",
                                 marker=dict(size=11, color=coul, symbol=sym, line=dict(color="white", width=1)),
                                 customdata=np.c_[s["individu_id"], s["vrai"], s["predit"]],
                                 hovertemplate="%{customdata[0]}<br>vrai %{customdata[1]} — prédit %{customdata[2]}"
                                               "<br>confiance %{x:.2f}<extra></extra>"))
    fig.add_vline(x=0.65, line_dash="dash", line_color=TEXT2, annotation_text="seuil 0,65")
    fig.update_layout(height=340, xaxis=dict(title="Confiance du modèle (moyenne des photos)", range=[0.3, 1.02]),
                      yaxis=dict(tickvals=[0, 1, 2], ticktext=["Classe", "Ordre", "Genre"], autorange="reversed"),
                      title="Des erreurs sûres d'elles existent : la confiance n'est pas une garantie")
    st.plotly_chart(fig, width="stretch")
    se = data.csv("micro_seuil.csv")
    if se is not None:
        st.dataframe(se.fillna({"erreurs_sures_d_elles": "aucune"}).rename(columns={"n_au_dessus": "au-dessus du seuil", "reussite_au_dessus": "réussite au-dessus",
                                        "n_en_dessous": "en dessous", "reussite_en_dessous": "réussite en dessous",
                                        "erreurs_sures_d_elles": "erreurs au-dessus du seuil"}),
                     hide_index=True, width="stretch")
        preuve("le seuil 0,65 a été fixé **a priori**. Mesuré après coup en validation : à la classe, les 23 coquillages "
               "au-dessus du seuil sont tous justes. À l'ordre, 3 erreurs passent au-dessus (lot04_ind3, lot20_ind3, "
               "lot20_ind4) : c'est pourquoi l'ordre affiche son score validé à côté de la prédiction.")
    source("results/micro_seuil.csv", "results/micro_cv_predictions.csv")

# ----------------------------------------------------------------- 5. non supervisé
with tab5:
    um = data.csv("micro_umap.csv")
    if um is None:
        missing("La carte UMAP", "python -m src.micro.unsupervised")
    else:
        with st.expander("Comment lire cette carte ?", icon="💡"):
            st.markdown("""
- **UMAP** résume les 768 nombres que DINOv2 donne pour chaque coquillage en 2 nombres (x, y), **sans utiliser
  aucune étiquette** : deux coquillages proches sur la carte = deux nacres qui se ressemblent.
  Les axes n'ont pas de sens, seules les **distances** comptent.
- **Un point = un coquillage d'entraînement** ; **☆ = un coquillage du jury**. La carte est construite avec
  l'entraînement seulement, puis le jury y est placé sans la modifier.
- **« Colorer par »** change seulement la couleur, pas la carte. Si une même couleur forme un groupe, la carte a
  retrouvé ce critère toute seule.
- **ARI** (*Adjusted Rand Index*) : un algorithme (KMeans) forme des groupes (« tas ») sans étiquettes ; l'ARI
  mesure leur accord avec les vrais groupes. **1** = accord parfait, **0** = pas mieux que le hasard.
""")
        couleur = st.radio("Colorer par", ["ordre", "classe", "lot"], horizontal=True)
        tr, te = um[um.split == "train"], um[um.split == "test"]
        fig = go.Figure()
        if couleur == "lot":
            fig.add_trace(go.Scatter(x=tr.x, y=tr.y, mode="markers+text", text=tr.lot.str[3:], textfont=dict(size=10, color=TEXT),
                                     marker=dict(size=22, color="#e6e6e6", line=dict(color="white", width=2)), name="Lot (numéro)",
                                     customdata=np.c_[tr.individu_id, tr.ordre.fillna("?")],
                                     hovertemplate="%{customdata[0]}<br>%{customdata[1]}<extra></extra>"))
        else:
            cmap = ORDRE_COLORS if couleur == "ordre" else CLASSE_COLORS
            for cat, g in tr.groupby(couleur):
                fig.add_trace(go.Scatter(x=g.x, y=g.y, mode="markers", name=f"{cat} ({len(g)})",
                                         marker=dict(size=13, color=cmap.get(cat, CHANCE), line=dict(color="white", width=2)),
                                         customdata=np.c_[g.individu_id, g.lot], hovertemplate="%{customdata[0]} — %{customdata[1]}<extra>" + cat + "</extra>"))
        fig.add_trace(go.Scatter(x=te.x, y=te.y, mode="markers+text", text=te.individu_id, textposition="bottom center",
                                 textfont=dict(size=10, color=TEXT2), name="Jury (projeté, sans étiquette)",
                                 marker=dict(symbol="star", size=18, color="white", line=dict(color=TEXT, width=1.5)),
                                 hovertemplate="%{text}<extra>jury</extra>"))
        for r in tr[(tr.lot == "lot20") & (tr.ordre == "Trochida")].itertuples():
            fig.add_annotation(x=r.x, y=r.y, text=r.individu_id, showarrow=True, arrowcolor=TEXT2, font=dict(size=10))
        fig.update_layout(height=520, xaxis=dict(visible=False), yaxis=dict(visible=False),
                          title="Carte des coquillages construite SANS étiquettes (les ☆ du jury y sont seulement placés)")
        st.plotly_chart(fig, width="stretch")
        ari = data.csv("micro_non_supervise.csv")
        if ari is not None:
            c = st.columns(len(ari))
            for col, r in zip(c, ari.itertuples()):
                col.metric(f"Accord avec : {r.reference} (ARI)", f"{r.ari:.2f}", f"{r.k_tas} tas", delta_color="off", delta_arrow="off",
                          help=f"KMeans forme {r.k_tas} groupes sans étiquettes ; l'ARI compare ces groupes aux vrais "
                               f"groupes par {r.reference}. 1 = accord parfait, 0 = hasard.")
        preuve("les groupes faits sans étiquette collent autant au lot qu'à la biologie (accord ≈ 0,3 sur 1) : le non "
               "supervisé sert à **explorer et contrôler** (il repère lot20_ind4 au milieu des Haliotis), le supervisé à "
               "**prédire**.", "Interprétation")
        source("results/micro_umap.csv", "results/micro_non_supervise.csv")
