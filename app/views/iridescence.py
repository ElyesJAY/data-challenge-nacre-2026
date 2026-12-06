import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from PIL import Image, ImageFilter

from app.lib import data
from app.lib.theme import CHANCE, GRID, IND_COLORS, IND_LABELS, SEQ_BLUE, TEXT, TEXT2
from app.lib.ui import header, missing, preuve, source

header("Iridescence : ce que mesure la réflectance",
       "La couleur de la nacre tourne avec l'angle d'éclairage : nous la mesurons sur des radiances calibrées, "
       "dans le masque de nacre seulement.")

if not data.thumb_path(6, 40).exists():
    missing("Les vignettes macro", "python run_macro.py && python -m src.common.dashboard_macro")
    st.stop()

ANGLES = list(range(0, 100, 10))


@st.cache_data(show_spinner=False)
def vignette(ind: int, angle: int, contour: bool) -> Image.Image:
    im = Image.open(data.thumb_path(ind, angle)).convert("RGB")
    if contour:
        m = Image.open(data.CACHE / "macro" / f"mask_ind{ind}.png").convert("L").resize(im.size)
        edge = m.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 40 else 0)
        edge = edge.filter(ImageFilter.MaxFilter(3))
        im.paste((242, 166, 0), mask=edge)
    return im


# ----------------------------------------------------------------- curseur d'angle
st.subheader("Faire tourner la lumière")
c1, c2, c3 = st.columns([2, 2, 1])
a = c1.selectbox("Coquillage", range(1, 7), index=5, format_func=lambda i: IND_LABELS[i])
b = c2.selectbox("Comparer avec", [None] + list(range(1, 7)), index=5,
                 format_func=lambda i: "—" if i is None else IND_LABELS[i])
contour = c3.toggle("Contour du masque", value=True)
angle = st.select_slider("Angle d'illumination", ANGLES, value=40, format_func=lambda v: f"{v}°")
cols = st.columns(2 if b else 1)
for col, i in zip(cols, [a, b] if b else [a]):
    col.image(vignette(i, angle, contour), caption=f"{IND_LABELS[i]} — {angle}°", width="stretch")
st.caption("Photo reconstruite à partir de toutes les poses, retouches annulées (calibration estimée sur ind1-5). Échelle d'affichage commune à "
           "tous les angles d'un même coquillage : les variations de luminosité et de couleur sont réelles.")

st.divider()

# ----------------------------------------------------------------- signature
f = data.config.FEATURES_DIR / "macro_signature_angle.csv"
if f.exists():
    sig = pd.read_csv(f)
    blocs = sig[sig["bloc"] != "tout"]
    tout = sig[sig["bloc"] == "tout"] if (sig["bloc"] == "tout").any() else blocs.groupby(["individu", "angle"], as_index=False).median(numeric_only=True)
    st.subheader("La couleur tourne avec l'angle")
    sel = st.multiselect("Coquillages", range(1, 7), default=[1, 3, 5, 6], format_func=lambda i: IND_LABELS[i])
    left, right = st.columns([1, 1])
    fig = go.Figure()
    for i in sel:
        t = tout[tout["individu"] == i].sort_values("angle")
        fig.add_trace(go.Scatter(x=t["u_moy"], y=t["v_moy"], mode="lines+markers", name=IND_LABELS[i],
                                 line=dict(color=IND_COLORS[i], width=2, dash="dash" if i == 6 else "solid"),
                                 marker=dict(size=9, color=IND_COLORS[i], line=dict(color="white", width=1.5)),
                                 customdata=t["angle"], hovertemplate="%{customdata}°<br>u′ %{x:.4f} · v′ %{y:.4f}<extra>" + IND_LABELS[i] + "</extra>"))
        t0 = t.iloc[0]
        fig.add_annotation(x=t0.u_moy, y=t0.v_moy, text="0°", showarrow=False, yshift=10, font=dict(size=10, color=TEXT2))
    fig.add_trace(go.Scatter(x=[0.1978], y=[0.4683], mode="markers", name="blanc D65",
                             marker=dict(symbol="cross", size=12, color=TEXT)))
    fig.update_layout(height=500, title="La couleur change avec l'angle (chromaticité u′v′, de 0° à 90°)", xaxis_title="u′", yaxis_title="v′",
                      legend=dict(orientation="h", yanchor="top", y=-0.15, x=0), margin=dict(t=50, b=10))
    left.plotly_chart(fig, width="stretch")

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=["Luminance relative (ln, 0 = maximum)", "Saturation des 10 % de pixels les plus colorés",
                                        "Part des pixels nettement colorés"])
    blocs = blocs.copy()
    blocs["lnY_rel"] = blocs["lnY_med"] - blocs.groupby(["individu", "bloc"])["lnY_med"].transform("max")
    for k, col in enumerate(["lnY_rel", "sat_p90", "frac_colore"], 1):
        for i in sel:
            g = blocs[blocs["individu"] == i].groupby("angle")[col].agg(["median", "min", "max"]).reset_index()
            fig.add_trace(go.Scatter(x=list(g.angle) + list(g.angle[::-1]), y=list(g["max"]) + list(g["min"][::-1]),
                                     fill="toself", fillcolor=IND_COLORS[i], opacity=0.12, line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"), row=k, col=1)
            fig.add_trace(go.Scatter(x=g.angle, y=g["median"], mode="lines+markers", name=IND_LABELS[i], showlegend=(k == 1),
                                     line=dict(color=IND_COLORS[i], width=2, dash="dash" if i == 6 else "solid"),
                                     marker=dict(size=7), hovertemplate="%{x}° : %{y:.3f}<extra>" + IND_LABELS[i] + "</extra>"),
                          row=k, col=1)
    fig.update_xaxes(title_text="angle d'illumination (°)", row=3, col=1)
    fig.update_layout(height=620, legend=dict(orientation="h", yanchor="top", y=-0.08, x=0), margin=dict(t=30))
    right.plotly_chart(fig, width="stretch")
    preuve("ind5 (Haliotis) et ind6 (jury) ont un reflet étroit et très saturé entre 40° et 60° ; les quatre autres "
           "renvoient la lumière de façon diffuse. Bandes = min–max sur 4 zones de la même coquille.")
    source("features/macro_signature_angle.csv")

st.divider()

# ----------------------------------------------------------------- angle du pic
st.subheader("Où, et à quel angle, chaque zone brille-t-elle ?")
i = st.selectbox("Coquillage ", range(1, 7), index=5, format_func=lambda k: IND_LABELS[k])
pf = data.DASH / "macro" / f"pic_ind{i}.npz"
if pf.exists():
    z = np.load(pf)
    pic = z["pic"]
    l, r = st.columns([1.6, 1])
    fig = go.Figure(go.Heatmap(z=pic, colorscale=[[k / 6, c] for k, c in enumerate(SEQ_BLUE)], zmin=0, zmax=90,
                               colorbar=dict(title="angle du pic (°)"), hovertemplate="pic à %{z:.0f}°<extra></extra>"))
    fig.update_layout(height=430, xaxis=dict(visible=False), yaxis=dict(visible=False, autorange="reversed", scaleanchor="x"),
                      title=f"Angle d'éclairage le plus lumineux, pixel par pixel — {IND_LABELS[i]}")
    l.plotly_chart(fig, width="stretch")
    v = pic[np.isfinite(pic)]
    h = pd.Series(v).value_counts(normalize=True).reindex(ANGLES, fill_value=0)
    fig = go.Figure(go.Bar(x=[f"{x}°" for x in h.index], y=h.values, marker_color=SEQ_BLUE[4],
                           hovertemplate="%{x} : %{y:.0%} des pixels<extra></extra>"))
    fig.update_layout(height=430, yaxis=dict(title="part des pixels de nacre", tickformat=".0%"),
                      title="Distribution de l'angle du pic")
    r.plotly_chart(fig, width="stretch")
    ang = data.config.FEATURES_DIR / "macro_angulaire.csv"
    if ang.exists():
        A = pd.read_csv(ang)
        A = A[A["bloc"] == "tout"].set_index("individu")
        cols_ = {"contraste_spec_med": "Contraste spéculaire (médiane)", "largeur_lobe_med": "Largeur du reflet (°)",
                 "pic_frac_30_60": "Part des pixels à pic entre 30° et 60°", "deplacement_couleur_p90": "Déplacement de couleur (10 % des pixels les plus forts)"}
        t = A[[c for c in cols_ if c in A.columns]].rename(columns=cols_)
        t.index = [IND_LABELS[k] for k in t.index]
        st.dataframe(t.round(3), width="stretch")
        source("features/macro_angulaire.csv")
