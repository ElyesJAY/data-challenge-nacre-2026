"""Démo « atelier de restauration » : déposer des photos micro d'UN objet nacré -> identification prudente."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from app.lib import data
from app.lib.theme import CHANCE, MAG_COLORS, SERIES, STATUS
from app.lib.ui import etat_badge, header, missing, preuve, statut_niveau

header("Analyser des photos de nacre",
       "Le geste du restaurateur : déposer quelques photos microscope d'un même objet, obtenir une réponse prudente.")

bundle = data.micro_bundle()
if bundle is None:
    missing("Le modèle micro", "python run_micro.py")
    st.stop()

Image.MAX_IMAGE_PIXELS = None


@st.cache_resource(show_spinner="Chargement de DINOv2 (une seule fois)…")
def _dino():
    import torch
    from src.micro.dinov2_extractor import get_device
    device = get_device()
    model = torch.hub.load("facebookresearch/dinov2", bundle["dinov2"], verbose=False).eval().to(device)
    return model, device


def fiche(img: Image.Image, recadrer: bool) -> np.ndarray:
    """Photo micro brute -> 768 nombres, EXACTEMENT le traitement de l'entraînement."""
    import torch
    from src.micro import features_colornorm_patches as fcp
    from src.micro.preprocess import OUT_WIDTH, Y0, Y1
    model, device = _dino()
    img = img.convert("RGB")
    if recadrer:
        img = img.crop((0, Y0, img.width, min(Y1, img.height)))
    img = img.resize((OUT_WIDTH, round(img.height * OUT_WIDTH / img.width)), Image.BICUBIC)
    with torch.no_grad():
        out = model.forward_features(fcp.prepare(img).to(device))
        v = torch.cat([out["x_norm_clstoken"], out["x_norm_patchtokens"].mean(1)], dim=1)
    return v.mean(0).float().cpu().numpy()


st.markdown("""
**Mode d'emploi.** Déposez **plusieurs photos du même objet** (idéalement au ×200, le grossissement le plus fiable).
Chaque photo vote ; la réponse s'arrête au niveau taxonomique où la confiance passe sous 0,65.
Les photos restent sur cette machine.""")

source_choice = st.radio("Photos", ["Déposer mes photos", "Exemple : photos d'un coquillage du jury"], horizontal=True)
images, noms = [], []
if source_choice == "Déposer mes photos":
    files = st.file_uploader("Photos microscope (.tif, .png, .jpg)", type=["tif", "tiff", "png", "jpg", "jpeg"],
                             accept_multiple_files=True)
    recadrer = st.checkbox("Photos brutes du microscope (retirer le bandeau de date en haut et l'échelle en bas)", value=True)
    for f in files or []:
        images.append(Image.open(f)); noms.append(f.name)
else:
    idx = data.micro_index()
    ind = st.selectbox("Coquillage", data.JURY)
    mags = st.multiselect("Grossissements", ["x200", "x500", "x1500"], default=["x200", "x500", "x1500"])
    sel = idx[(idx.individu_id == ind) & (idx.grossissement.isin(mags))]
    recadrer = False                                    # le cache est déjà recadré
    for p, z, m in zip(sel["cache_path"], sel["zone_id"], sel["grossissement"]):
        images.append(Image.open(p)); noms.append(f"{z} {m}")

if not images:
    st.stop()

with st.spinner(f"Analyse de {len(images)} photo(s)…"):
    from src.micro.predict import identifier, probas_par_niveau, resume
    X = np.stack([fiche(im, recadrer) for im in images])
    probas = probas_par_niveau(bundle, X)
    moy = {lv: p.mean() for lv, p in probas.items()}
    res = identifier(bundle, moy)

etat = "Identifié" if res[0]["statut"] == "ok" else "Indéterminé"
st.markdown(f"## {etat_badge(etat)} &nbsp; {resume(res)}", unsafe_allow_html=True)

sc = data.micro_scores()
cols = st.columns(4)
for col, r in zip(cols, res):
    with col.container(border=True):
        st.markdown(f"**{r['niveau'].capitalize()}**")
        st.markdown(f"### {r['prediction'] or '—'}")
        if r["confiance"] is not None:
            st.caption(f"confiance {r['confiance']:.2f}")
        st.caption(statut_niveau(r["statut"]))
        if r["niveau"] == "espece":
            st.caption("non validé (exploratoire)")
        elif sc is not None:
            v = sc[(sc.niveau == r["niveau"]) & (sc.grossissement == "all")].iloc[0]
            st.caption(f"fiabilité mesurée : {v.bien_classes}/{v.n_coquillages} en lot caché")

pb = probas["classe"]["Bivalve"].values
fig = go.Figure(go.Scatter(x=pb, y=np.random.default_rng(0).uniform(-0.2, 0.2, len(pb)), mode="markers",
                           marker=dict(size=12, color=SERIES[0], line=dict(color="white", width=1.5)),
                           text=noms, hovertemplate="%{text}<br>P(Bivalve) = %{x:.2f}<extra></extra>"))
fig.add_vrect(x0=0.35, x1=0.65, fillcolor=STATUS["warning"], opacity=0.15, line_width=0)
fig.add_vline(x=float(pb.mean()), line_color="#191919", annotation_text=f"vote : {pb.mean():.2f}")
fig.update_layout(height=200, title="Vote de chaque photo (classe)", yaxis=dict(visible=False),
                  xaxis=dict(range=[-0.04, 1.04], tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1], title="← Gastéropode     P(Bivalve)     Bivalve →"))
st.plotly_chart(fig, width="stretch")

refs = None
try:
    import joblib
    refs = joblib.load(data.config.MODELS_DIR / "micro" / "micro_references.joblib")
except Exception:
    pass
if refs is not None:
    f = X.mean(0)
    R = refs["fiches"] / np.linalg.norm(refs["fiches"], axis=1, keepdims=True)
    sim = R @ (f / np.linalg.norm(f))
    top = np.argsort(-sim)[:3]
    m = refs["meta"].iloc[top].assign(similarite=sim[top].round(3))
    st.markdown("**Coquillages de référence les plus ressemblants** (explication par l'exemple)")
    st.dataframe(m[["individu_id", "classe", "ordre", "genre", "similarite"]], hide_index=True, width="stretch")

preuve("outil d'aide à la décision, pas un verdict : il s'abstient sous le seuil de confiance, ne couvre que 3 ordres "
       "et 2 genres, et n'a été validé que sur les conditions d'acquisition de ce jeu de données (même microscope).",
       "Attention")
