from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

from app.lib import data
from app.lib.theme import CHANCE, CLASSE_COLORS, SEQ_BLUE, SERIES, STATUS, TEXT2
from app.lib.ui import header, missing, preuve, source

header("Données & qualité", "Les données avaient des pièges. Voici comment nous les avons trouvés et traités.")

ds = data.dataset_csv()
idx = data.micro_index()
if ds is None:
    missing("Le jeu de données", "placer dataset_etudiants/ et dataset_jury/ dans DataChallenge_Nacre/")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["Inventaire", "Le piège du lot", "Micro : préparation", "Macro : registre et calibration"])

# ----------------------------------------------------------------- inventaire
with tab1:
    c = st.columns(4)
    c[0].metric("Images", f"{len(ds)}", f"{(ds.jeu == 'jury').sum()} pour le jury", delta_color="off", delta_arrow="off")
    c[1].metric("Coquillages", f"{ds.individu_id.nunique()}", "lot20_ind3 micro passé en entraînement", delta_color="off", delta_arrow="off")
    c[2].metric("Lots", f"{ds.lot.nunique()}")
    c[3].metric("En macro ET en micro", "6", "tous du lot20", delta_color="off", delta_arrow="off")
    mag = "micro ×" + ds.grossissement.fillna("").str.split("x").str[-1]
    inv = (ds.assign(src=np.where(ds.dossier == "micro", mag, "macro"))
             .pivot_table(index="individu_id", columns="src", values="nom_image", aggfunc="count", fill_value=0))
    inv = inv[[c for c in ["micro ×200", "micro ×500", "micro ×1500", "macro"] if c in inv.columns]]
    taxo = ds.drop_duplicates("individu_id").set_index("individu_id")[["jeu", "classe", "ordre", "genre", "espece"]]
    if idx is not None:
        j = idx.drop_duplicates("individu_id").set_index("individu_id")["split"].map({"train": "entraînement", "test": "jury"})
        taxo["jeu"] = j.reindex(taxo.index).fillna(taxo["jeu"])
    inv = taxo.join(inv).fillna("—")
    st.dataframe(inv, width="stretch", height=420)
    preuve("on identifie un **coquillage**, pas une image : un coquillage a 15 à 108 photos micro. Les étiquettes « Inconnu » "
           "(surtout l'espèce) sont traitées comme des valeurs manquantes.")
    st.caption("Correction confirmée par les organisateurs (05/12) : les images micro de lot20_ind3 font partie de "
               "l'entraînement (Gastéropode > Trochida > Monodonta).")

# ----------------------------------------------------------------- piège du lot
with tab2:
    if idx is not None:
        t = idx[idx.split == "train"].drop_duplicates("individu_id")
        ct = pd.crosstab(t["lot"].map(lambda l: f"lot{l:02d}"), t["classe"])
        fig = go.Figure()
        for cl in ["Bivalve", "Gasteropode"]:
            fig.add_trace(go.Bar(x=ct.index, y=ct.get(cl, 0), name=cl, marker_color=CLASSE_COLORS[cl],
                                 hovertemplate="%{x}<br>%{y} coquillage(s) " + cl + "<extra></extra>"))
        fig.update_layout(barmode="stack", height=330, yaxis_title="coquillages", title="Classe par lot : un seul lot est mixte (lot20)")
        st.plotly_chart(fig, width="stretch")
        preuve("chaque lot a été photographié le même jour, avec le même éclairage. Un modèle peut apprendre à reconnaître "
               "**la séance** (couleur, date incrustée) au lieu de la nacre. D'où : recadrage de la date, normalisation des "
               "couleurs, et validation en cachant **un lot entier** à chaque tour (13 unités indépendantes, pas 28).")
        fig = go.Figure()
        for lot, g in idx.groupby("lot"):
            fig.add_trace(go.Box(y=g["nettete"], name=f"lot{lot:02d}", marker_color=SERIES[7] if lot == 20 else SERIES[0],
                                 boxpoints=False, showlegend=False))
        fig.update_layout(height=320, yaxis=dict(type="log", title="netteté (variance du laplacien, échelle log)"),
                          title="Le lot20 (celui d'ind6) est nettement plus flou")
        st.plotly_chart(fig, width="stretch")
        source("cache/micro/index_micro.csv")

# ----------------------------------------------------------------- micro préparation
with tab3:
    from src.micro.preprocess import Y0, Y1
    ex = ds[(ds.dossier == "micro") & (ds.jeu == "entraînement")].iloc[0]
    base = data.config.TRAIN_DIR
    p = base / "micro" / ex["sous_dossier"] / ex["nom_image"]
    if p.exists():
        im = Image.open(p).convert("RGB")
        dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle([0, 0, im.width, Y0], fill=(236, 70, 71, 110))
        dr.rectangle([0, Y1, im.width, im.height], fill=(236, 70, 71, 110))
        dr.rectangle([0, Y0, im.width - 1, Y1], outline=(37, 125, 224, 255), width=6)
        l, r = st.columns([1.4, 1])
        l.image(im, caption="Photo brute : bandes rouges retirées (date en haut → trahit le lot ; objectif et échelle en bas)",
                width="stretch")
        r.markdown(f"""
**1. Recadrage** lignes {Y0}–{Y1} : supprime la date incrustée, qui permettrait de reconnaître le lot.

**2. Réduction** à 1024 px de large (PNG sans perte).

**3. Couleur « gray world »** : ramène la moyenne R, V, B à la même valeur. Retire la dominante d'éclairage
du microscope (propre à chaque séance), garde les variations internes (l'irisation).

**4. 8 carrés de 224 px** vus par DINOv2 sans réduction : la texture fine des tablettes est conservée.

**5. DINOv2 gelé** (ViT-S/14, Meta) : chaque image devient 768 nombres. Aucun réentraînement : robuste avec peu de données.
""")
    res = data.csv("micro_resultats.csv")
    if res is not None:
        last = res.drop_duplicates(["features", "unite", "grossissement", "cv", "niveau"], keep="last")
        a = last[(last.cv == "lot") & (last.grossissement == "all") & (last.unite == "image") & last.niveau.isin(["classe", "ordre", "genre"])]
        noms = {"vits14_global": "Image brute réduite", "vits14_gray": "Niveaux de gris", "vits14_colornorm_patches": "Couleur normalisée + 8 carrés (retenue)"}
        fig = go.Figure()
        for k, (f, nom) in enumerate(noms.items()):
            s = a[a.features == f].set_index("niveau").reindex(["classe", "ordre", "genre"])
            if len(s.dropna(how="all")):
                fig.add_trace(go.Bar(x=["Classe", "Ordre", "Genre"], y=s["balanced_acc"], name=nom, marker_color=SERIES[k],
                                     text=[f"{int(b)}/{int(n)}" for b, n in zip(s.bien_classes, s.n_coquillages)],
                                     textposition="inside", insidetextanchor="start", textfont=dict(color="white")))
        fig.update_layout(barmode="group", height=340, yaxis=dict(range=[0, 1.05], title="Score équilibré (0,5 = hasard, 1 = parfait)"),
                          title="Corriger l'éclairage ne coûte rien ; retirer la couleur fait baisser le score")
        st.plotly_chart(fig, width="stretch")
        source("results/micro_resultats.csv")

# ----------------------------------------------------------------- macro
with tab4:
    st.markdown("**Registre des anomalies trouvées dans les images macro**")
    reg = pd.DataFrame([
        ("TIFF non linéaires (darktable, module filmic) : l'inverse sRGB se trompe d'un facteur ~2", "Majeur",
         "Courbe de retouche estimée sur ind1-5 (méthode de Debevec-Malik)"),
        ("Balance des blancs automatique, différente à chaque image", "Majeur", "Annulée par image, puis balance commune"),
        ("Ouverture confondue avec la classe (bivalves à f/5,6)", "Majeur", "Radiance divisée par t/N² ; signalé au jury"),
        ("Cadrage différent ; ind4 posé sur un support beige (37 % du cadre)", "Modéré", "Masque de nacre par individu, support retiré"),
        ("Fichiers 204-209 d'ind3 corrompus ; 3 images d'ind3 en portrait", "Modéré", "Détection automatique ; fichiers retransmis par le jury ; rotation corrigée"),
        ("Changement d'éclairage pendant la série 90° d'ind5", "Modéré", "Poses incohérentes exclues ; tout refait sans 90° : conclusions inchangées"),
    ], columns=["Anomalie", "Gravité", "Traitement"])
    st.dataframe(reg, hide_index=True, width="stretch")
    im_ = data.csv("index_macro.csv", "macro")
    if im_ is not None:
        lis = im_.groupby("individu")["lisible"].agg(["sum", "count"])
        st.caption("Images lisibles dans cette exécution : " + " · ".join(f"ind{i} {int(r['sum'])}/{int(r['count'])}" for i, r in lis.iterrows()))
    cal = data.csv("calibration_validation.csv", "macro")
    if cal is not None:
        st.markdown("**Calibration radiométrique : erreur entre poses d'une même série (validation croisée, ind1-5)**")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=cal["methode"], y=cal["ecart_lum_median"], name="Écart médian", marker_color=SERIES[0]))
        fig.add_trace(go.Bar(x=cal["methode"], y=cal["biais_lum_median"].abs(), name="|Biais| médian", marker_color=SERIES[1]))
        fig.update_layout(barmode="group", height=330, yaxis=dict(title="erreur relative de luminance", tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
        preuve("sur ind6, jamais utilisé pour l'ajustement, l'erreur entre poses passe de 12,3 % à 1,9 % après calibration "
               "(contrôle indépendant). Sans cette correction, toutes les mesures de luminance et de couleur seraient faussées.")
    for fname, cap in [("masques_nacre.png", "Masques de nacre (angle 40°) : les descripteurs ne viennent que de la nacre"),
                       ("calibration_courbe.png", "Courbe de réponse estimée")]:
        p = data.figure(fname)
        if p:
            st.image(str(p), caption=cap, width="stretch")
    st.info("**Règle anti-fuite.** Les coquillages du jury n'ajustent aucune étape : courbe de réponse, balance des blancs de "
            "référence, seuils, normalisations, réductions de dimension, sélection de variables, modèles, et même la carte non supervisée "
            "(construite sur l'entraînement, le jury y est seulement placé).", icon="🔒")
