"""Résultats de l'analyse : réponse, vue d'ensemble, votes des photos, fiabilité du modèle."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.lib import analyse, data
from app.lib.theme import CHANCE, MAG_COLORS, NOMS_MAG, ORDRE_COLORS, SEQ_BLUE, SERIES, STATUS, TEXT
from app.lib.ui import carte, etapes, grille, header, niveau, statut_niveau, verdict

header("Résultats", "La réponse, sa fiabilité, et ce sur quoi elle repose.")

res = st.session_state.get("analyse")
if res is None:
    etapes(1)
    grille([carte("🔬", "Aucune analyse pour l'instant",
                  "Déposez les photos microscope d'un objet dans la page **Application**, ou essayez un exemple.")])
    st.page_link("views/application.py", label="Aller à l'Application", icon=":material/biotech:")
    st.stop()

etapes(3)
NOMS = {"classe": "Classe", "ordre": "Ordre", "genre": "Genre", "espece": "Espèce"}
sc = data.micro_scores()
cvp = data.csv("micro_cv_predictions.csv")
idx = data.micro_index()
seuil = res["seuil"]
pp = res["par_photo"]
mags = pp["grossissement"].map(lambda m: NOMS_MAG.get(m, "inconnu"))


def fiabilite(lv: str) -> str:
    if lv == "espece" or sc is None:
        return "Indicatif seulement : non validé"
    s = data.score(lv)
    return f"Fiabilité : {s.bien_classes}/{s.n_coquillages} coquillages bien reconnus lors des tests"


def guide(texte: str) -> None:
    st.caption(f"{texte} Plus de détails : page *Lire les résultats*.")


tab1, tab2, tab3, tab4 = st.tabs(["🎯 Résultat", "📊 Dashboard", "📶 Histogramme", "🧮 Matrice de confusion"])

with tab1:
    verdict(res["etat"], f"{res['objet']} · {res['n_photos']} photo(s) analysée(s)", analyse.phrase(res))

    grille([niveau(NOMS[r["niveau"]], r["prediction"], r["confiance"], r["statut"], fiabilite(r["niveau"]), seuil,
                   "Non proposée" if r["niveau"] == "espece" and r["statut"] != "ok" else None)
            for r in res["niveaux"]], colonnes=4)
    st.caption(f"Un niveau n'est retenu que si la confiance atteint {seuil:.0%}. En dessous, le modèle s'arrête "
               "plutôt que de risquer une erreur.")

    conseils = {
        "Identifié": ("success", "Réponse fiable au niveau indiqué. Pour aller plus loin (espèce, provenance), un "
                                 "examen par un spécialiste reste nécessaire.", "✅"),
        "Indéterminé": ("warning", "Le modèle hésite. Ajoutez des photos **nettes** de **zones différentes**, "
                                   "de préférence au **×200**, puis relancez l'analyse. Si le doute persiste, "
                                   "faites appel à un spécialiste.", "⚠️"),
        "Hors domaine": ("error", "Les photos ne ressemblent à aucun coquillage de référence. Causes possibles : "
                                  "autre microscope ou réglages très différents, matériau qui n'est pas de la nacre "
                                  "(imitation, nacre retravaillée), ou espèce absente de la collection.", "⛔"),
    }
    kind, txt, ico = conseils[res["etat"]]
    getattr(st, kind)(f"**Que faire ?** {txt}", icon=ico)
    for a in res.get("avertissements", []):
        st.caption(f"⚠️ {a}")

    v = res["voisins"]
    if v is not None:
        st.markdown("#### Coquillages de référence les plus ressemblants")
        st.caption("Ressemblance de la microstructure, de 0 à 1 : elle aide à comprendre la réponse.")
        thumbs = {}
        if idx is not None:
            for i in v["individu_id"]:
                p = idx[(idx.individu_id == i) & (idx.grossissement == "x200")]["cache_path"]
                if len(p) and Path(p.iloc[0]).exists():
                    thumbs[i] = p.iloc[0]
        cols = st.columns(len(v))
        for col, r in zip(cols, v.itertuples()):
            with col.container(border=True):
                if r.individu_id in thumbs:
                    st.image(thumbs[r.individu_id], width="stretch")
                st.markdown(f"**{r.genre if isinstance(r.genre, str) else r.ordre}**")
                st.caption(f"{r.classe} › {r.ordre}")
                st.progress(float(np.clip(r.ressemblance, 0, 1)), text=f"ressemblance {r.ressemblance:.3f}")

    st.markdown("#### Télécharger")
    lignes = ["MEG APP — fiche d'analyse", f"Objet : {res['objet']}", f"Réponse : {res['etat']}",
              analyse.phrase(res).replace("**", ""), f"Photos analysées : {res['n_photos']}", ""]
    for r in res["niveaux"]:
        conf = f"{r['confiance']:.2f}" if r["confiance"] is not None else "—"
        lignes.append(f"{NOMS[r['niveau']]} : {r['prediction'] or '—'} (confiance {conf}, {statut_niveau(r['statut'])}, "
                      f"fiabilité {fiabilite(r['niveau'])})")
    if v is not None:
        lignes += ["", "Références les plus ressemblantes :"] + [
            f"  {r.classe} › {r.ordre} › {r.genre} ({r.ressemblance:.3f})" for r in v.itertuples()]
    lignes += ["", "Aide à la décision : confirmer par un spécialiste en cas d'enjeu."]
    c1, c2 = st.columns(2)
    c1.download_button("Fiche d'analyse (texte)", "\n".join(lignes).encode("utf-8"), file_name="fiche_meg_app.txt",
                       icon="📄", width="stretch")
    c2.download_button("Détail photo par photo (CSV)", pp.round(4).to_csv(index=False).encode("utf-8"),
                       file_name="photos_meg_app.csv", icon="📊", width="stretch")

with tab2:
    guide("Vue d'ensemble de l'analyse : quelles photos, de quelle qualité, et où se place l'objet parmi les références.")
    atteint = [r for r in res["niveaux"] if r["statut"] == "ok" and r["niveau"] != "espece"]
    c = st.columns(4)
    c[0].metric("Photos analysées", res["n_photos"])
    c[1].metric("Niveau atteint", NOMS[atteint[-1]["niveau"]] if atteint else "aucun")
    c[2].metric("Confiance (classe)", f"{res['niveaux'][0]['confiance']:.0%}")
    if res["domaine"]:
        d = res["domaine"]
        c[3].metric("Ressemblance à la collection", f"{d['ressemblance_max']:.3f}",
                    "dans le domaine" if not d["hors_domaine"] else "hors domaine", delta_color="off", delta_arrow="off",
                    help=f"Ressemblance au coquillage de référence le plus proche. Entre références, elle vaut au "
                         f"moins {d['seuil']:.3f} (typiquement {d['typique']:.3f}). En dessous : hors domaine.")

    l, r = st.columns(2)
    with l:
        n = mags.value_counts().reindex(["×200", "×500", "×1500", "inconnu"]).dropna()
        fig = go.Figure(go.Bar(x=n.index, y=n.values, marker_color=[MAG_COLORS.get(k.replace("×", "x"), CHANCE) for k in n.index],
                               text=n.values, textposition="outside", hovertemplate="%{x} : %{y} photo(s)<extra></extra>"))
        fig.update_layout(height=300, title="Photos par grossissement", yaxis=dict(title="photos", range=[0, max(n.values) * 1.25]), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with r:
        fig = go.Figure()
        if idx is not None:
            for m in ["x200", "x500", "x1500"]:
                q = idx.loc[idx.grossissement == m, "nettete"].quantile([0.1, 0.9])
                fig.add_trace(go.Scatter(x=[q.iloc[0], q.iloc[1]], y=[NOMS_MAG[m]] * 2, mode="lines",
                                         line=dict(color=SEQ_BLUE[1], width=14), name="collection de référence (80 % central)",
                                         showlegend=(m == "x200"), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=pp["nettete"], y=mags, mode="markers", name="vos photos",
                                 marker=dict(size=10, color=SERIES[1], line=dict(color="white", width=1.5)),
                                 text=pp["photo"], hovertemplate="%{text}<br>netteté %{x:.0f}<extra></extra>"))
        fig.update_layout(height=300, title="Netteté de vos photos", xaxis=dict(type="log", title="netteté (échelle log)"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Une photo nettement à gauche de la bande bleue est plus floue que les photos de référence.")

    um = data.csv("micro_umap.csv")
    refs = analyse.references()
    if um is not None and refs is not None:
        tr = um[um.split == "train"].set_index("individu_id")
        sim = refs["fiches"] @ (res["fiche"] / np.linalg.norm(res["fiche"]))
        top = np.argsort(-sim)[:3]
        ids = refs["meta"].iloc[top]["individu_id"].values
        w = np.clip(sim[top], 1e-6, None)
        if all(i in tr.index for i in ids):
            x0, y0 = np.average(tr.loc[ids, "x"], weights=w), np.average(tr.loc[ids, "y"], weights=w)
            fig = go.Figure()
            for cat, g in tr.groupby("ordre"):
                fig.add_trace(go.Scatter(x=g.x, y=g.y, mode="markers", name=f"{cat}",
                                         marker=dict(size=12, color=ORDRE_COLORS.get(cat, CHANCE), line=dict(color="white", width=1.5)),
                                         text=g["genre"].fillna(g["ordre"]), hovertemplate="%{text}<extra>" + cat + "</extra>"))
            fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers+text", text=["votre objet"], textposition="top center",
                                     name="votre objet", marker=dict(symbol="star", size=22, color="white", line=dict(color=TEXT, width=2))))
            fig.update_layout(height=440, xaxis=dict(visible=False), yaxis=dict(visible=False),
                              title="Votre objet parmi les coquillages de référence (couleur = ordre)")
            st.plotly_chart(fig, width="stretch")
            st.caption("Carte de ressemblance : deux points proches ont une microstructure semblable. La position de "
                       "votre objet est approximative (placée près de ses 3 références les plus ressemblantes).")

    st.markdown("#### Photo par photo")
    pb = pp.get("classe:Bivalve")
    t = pd.DataFrame({"photo": pp["photo"], "grossissement": mags, "netteté": pp["nettete"].round(0)})
    if pb is not None:
        t["vote (classe)"] = np.where(pb >= 0.5, "Bivalve", "Gasteropode")
        t["probabilité Bivalve"] = pb.round(2)
    st.dataframe(t, hide_index=True, width="stretch",
                 column_config={"probabilité Bivalve": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

with tab3:
    guide("Chaque photo donne son avis ; la réponse est la moyenne des avis. Votes groupés = réponse solide ; "
          "votes dispersés = hésitation.")
    niveaux_dispo = [lv for lv in ["classe", "ordre", "genre"] if lv in res["probas"]]
    lv = st.radio("Niveau", niveaux_dispo, horizontal=True, format_func=lambda k: NOMS[k])
    P = res["probas"][lv]
    rlv = next(r for r in res["niveaux"] if r["niveau"] == lv)
    cat = rlv["prediction"] or res["moyennes"][lv].idxmax()
    vals = P[cat].values
    fig = go.Figure()
    for m in ["x200", "x500", "x1500", "inconnu"]:
        sel = (pp["grossissement"] == m).values
        if sel.any():
            fig.add_trace(go.Histogram(x=vals[sel], xbins=dict(start=0, end=1.0001, size=0.1), name=NOMS_MAG.get(m, "inconnu"),
                                       marker_color=MAG_COLORS.get(m, CHANCE), marker_line=dict(color="white", width=1),
                                       hovertemplate="%{x}<br>%{y} photo(s)<extra>" + NOMS_MAG.get(m, "inconnu") + "</extra>"))
    fig.add_vline(x=seuil, line_dash="dash", line_color=STATUS["good"], annotation_text=f"seuil {seuil:.2f}")
    fig.add_vline(x=float(vals.mean()), line_color=TEXT, annotation_text=f"moyenne {vals.mean():.2f}", annotation_position="top left")
    fig.update_layout(barmode="stack", height=380, bargap=0.05,
                      xaxis=dict(range=[-0.02, 1.02], title=f"probabilité « {cat} » donnée par chaque photo"),
                      yaxis_title="nombre de photos", title=f"{NOMS[lv]} : vote des photos pour « {cat} »")
    st.plotly_chart(fig, width="stretch")
    pour = int((vals >= 0.5).sum())
    st.markdown(f"**{pour} photo(s) sur {len(vals)}** penchent pour **{cat}** (probabilité ≥ 0,5). "
                f"Moyenne : **{vals.mean():.2f}** — seuil pour répondre : {seuil:.2f}.")
    if len(P.columns) > 2:
        st.markdown("**Moyenne par catégorie**")
        m = res["moyennes"][lv].sort_values()
        fig = go.Figure(go.Bar(x=m.values, y=m.index, orientation="h", marker_color=SERIES[0],
                               text=[f"{x:.2f}" for x in m.values], textposition="outside"))
        fig.add_vline(x=seuil, line_dash="dash", line_color=STATUS["good"])
        fig.update_layout(height=60 + 40 * len(m), xaxis=dict(range=[0, 1.1]), showlegend=False)
        st.plotly_chart(fig, width="stretch")

with tab4:
    guide("Le modèle a été testé sur des coquillages qu'il n'avait jamais vus. Ligne = vraie catégorie, colonne = "
          "réponse du modèle ; la diagonale compte les bonnes réponses.")
    if cvp is None:
        st.info("Résultats de test introuvables (results/micro_cv_predictions.csv).")
    else:
        niveaux = [lv for lv in ["classe", "ordre", "genre"]]
        lv = st.radio("Niveau ", niveaux, horizontal=True, format_func=lambda k: NOMS[k])
        d = cvp[(cvp.grossissement == "all") & (cvp.niveau == lv)]
        cats = sorted(set(d.vrai) | set(d.predit))
        M = pd.crosstab(d.vrai, d.predit).reindex(index=cats, columns=cats, fill_value=0)
        rep = next(r for r in res["niveaux"] if r["niveau"] == lv)["prediction"]
        fig = go.Figure(go.Heatmap(z=M.values, x=[f"répond {c}" for c in cats], y=cats, text=M.values,
                                   texttemplate="%{text}", colorscale=[[0, "#f5f7fa"], [1, SEQ_BLUE[5]]], showscale=False,
                                   hovertemplate="vrai : %{y}<br>%{x}<br>%{z} coquillage(s)<extra></extra>"))
        if rep in cats:
            j = cats.index(rep)
            fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=-0.5, y1=len(cats) - 0.5,
                          line=dict(color=STATUS["warning"], width=3))
        fig.update_layout(height=120 + 70 * len(cats), yaxis=dict(autorange="reversed", title="vraie catégorie"),
                          title=f"{NOMS[lv]} : {int(np.trace(M.values))}/{int(M.values.sum())} coquillages bien reconnus")
        st.plotly_chart(fig, width="stretch")
        if rep in cats:
            col = M[rep]
            st.markdown(f"Quand le modèle répond **« {rep} »**, il avait raison **{int(col.get(rep, 0))} fois sur "
                        f"{int(col.sum())}** lors des tests (colonne encadrée).")
        else:
            st.markdown("Le modèle ne s'est pas prononcé à ce niveau pour votre objet.")
        st.caption("Chaque case compte des coquillages (toutes leurs photos ont voté ensemble). Plus la case est "
                   "foncée, plus elle contient de coquillages.")
