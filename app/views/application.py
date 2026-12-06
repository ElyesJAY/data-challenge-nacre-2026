"""Application : déposer les photos d'un objet et lancer l'analyse."""
from pathlib import Path

import streamlit as st
from PIL import Image

from app.lib import analyse, data
from app.lib.ui import carte, chips, etapes, header

header("Application", "Déposez les photos microscope d'un même objet, puis lancez l'analyse.")
fil = st.empty()
etapes(1, fil)

if data.micro_bundle() is None:
    st.error("Le modèle d'identification est introuvable (models/micro/micro_model.joblib). "
             "Lancez `python run_micro.py` depuis la racine du projet.", icon="⛔")
    st.stop()

GROSS = {"Lire dans le nom du fichier": None, "×200": "x200", "×500": "x500", "×1500": "x1500", "Inconnu": "inconnu"}

idx = data.micro_index()
exemples_dispo = idx is not None and Path(idx["cache_path"].iloc[0]).exists()
sources = ["Mes photos"] + (["Un exemple"] if exemples_dispo else [])
if st.session_state.get("source") not in sources:
    st.session_state["source"] = "Mes photos"
source = st.segmented_control("Photos à analyser", sources, key="source", required=True)

photos: list[analyse.Photo] = []
objet = ""

gauche, droite = st.columns([2, 1], gap="large")
with droite:
    st.html(carte("💡", "Pour une réponse fiable",
                  "• **5 photos ou plus**, de zones différentes de l'objet\n• De préférence au **×200**\n"
                  "• Photos **nettes**, sans reflet blanc saturé\n• Les **fichiers d'origine** du microscope : "
                  "la date et l'échelle incrustées sont retirées automatiquement"))

with gauche:
    if source == "Mes photos":
        c1, c2 = st.columns([3, 2])
        objet = c1.text_input("Référence de l'objet (facultatif)", placeholder="ex. bouton n° 12, inventaire 2026-034")
        g = c2.selectbox("Grossissement", list(GROSS), help="Le nom des fichiers du microscope contient souvent "
                         "« 200x500 » : le grossissement est alors lu automatiquement.")
        files = st.file_uploader("Photos microscope d'un **même objet** (TIFF, PNG, JPEG)",
                                 type=["tif", "tiff", "png", "jpg", "jpeg"], accept_multiple_files=True)
        erreurs = []
        for f in files or []:
            try:
                photos.append(analyse.preparer(f.name, f.getvalue(), GROSS[g]))
            except Exception as e:
                erreurs.append(f"{f.name} : {type(e).__name__}")
        if erreurs:
            st.warning("Fichiers illisibles, ignorés :  \n" + "  \n".join(erreurs), icon="⚠️")
    else:
        jury = [i for i in data.JURY if i in set(idx["individu_id"])]
        noms = {i: f"Exemple {k + 1}" for k, i in enumerate(jury)}
        c1, c2 = st.columns([1, 2])
        choix = c1.selectbox("Exemple", jury, format_func=lambda i: noms[i])
        mags = c2.multiselect("Grossissements", ["x200", "x500", "x1500"], default=["x200", "x500", "x1500"],
                              format_func=lambda m: m.replace("x", "×"))
        objet = noms[choix]
        sel = idx[(idx.individu_id == choix) & (idx.grossissement.isin(mags))]
        zones = {z: k + 1 for k, z in enumerate(dict.fromkeys(sel["zone_id"]))}
        for p, z, m, n in zip(sel["cache_path"], sel["zone_id"], sel["grossissement"], sel["nettete"]):
            photos.append(analyse.Photo(f"zone {zones[z]:02d}", Image.open(p).convert("RGB"), m, float(n), True))
        st.caption("Photos d'objets de démonstration dont l'identité n'a pas été communiquée au modèle.")

if not photos:
    st.stop()

st.divider()
etapes(2, fil)
st.markdown(f"#### {len(photos)} photo(s) prête(s)")
ordre = ["x200", "x500", "x1500", "inconnu"]
n_mag = {g: sum(ph.grossissement == g for ph in photos) for g in ordre}
chips([f"{g.replace('x', '×')} : {n} photo(s)" for g, n in n_mag.items() if n])

cols = st.columns(6)
for k, ph in enumerate(photos[:12]):
    nom = Path(ph.nom).stem
    legende = nom if ph.grossissement[1:] in nom else f"{nom} · {ph.grossissement.replace('x', '×')}"
    cols[k % 6].image(ph.image, caption=legende[:24], width="stretch")
if len(photos) > 12:
    st.caption(f"… et {len(photos) - 12} autres.")

conseils = []
if len(photos) < 5:
    conseils.append("moins de 5 photos : la réponse sera moins solide")
avert = sorted({a for ph in photos for a in ph.avertissements})
for a in conseils + avert:
    st.warning(a.capitalize() + ".", icon="⚠️")

if st.button("Lancer l'analyse", type="primary", icon=":material/play_arrow:", width="stretch"):
    barre = st.progress(0.0, text="Analyse des photos…")
    res = analyse.analyser(photos, lambda k, n: barre.progress(k / n, text=f"Photo {k}/{n}"))
    barre.empty()
    res["objet"] = objet or "Objet sans référence"
    res["photos"] = [ph.image.copy() for ph in photos[:24]]
    res["noms"] = [ph.nom for ph in photos]
    res["avertissements"] = conseils + avert
    st.session_state["analyse"] = res
    st.switch_page("views/resultats.py")
