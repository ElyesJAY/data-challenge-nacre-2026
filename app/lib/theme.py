"""Couleurs de MEG APP et gabarit commun des graphiques.

Charte « nacre » : fond blanc nacré, encre bleu profond, reflets irisés pour l'habillage.
Les graphiques gardent une palette catégorielle lisible par les daltoniens, attribuée dans un ordre fixe.
Les couleurs de statut sont réservées aux réponses (toujours avec icône et texte).
"""
import plotly.graph_objects as go
import plotly.io as pio

INK, MUTED, PRIMARY = "#1b2b3a", "#5b6b7a", "#1f6f8b"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, CHANCE = INK, MUTED, "#e7e3ec", "#9c9c9c"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

STATUS = {"good": "#0f8a5f", "warning": "#d99a00", "critical": "#c4393b"}
ETATS = {
    "Identifié": (STATUS["good"], "✅"),
    "Indéterminé": (STATUS["warning"], "⚠️"),
    "Hors domaine": (STATUS["critical"], "⛔"),
}

CLASSE_COLORS = {"Bivalve": SERIES[0], "Gasteropode": SERIES[1]}
ORDRE_COLORS = {"Pteriida": SERIES[0], "Lepetellida": SERIES[1], "Trochida": SERIES[2],
                "Veneroida": SERIES[3], "Ostreida": SERIES[4], "Pectinida": SERIES[5],
                "Unionoida": SERIES[6]}
MAG_COLORS = {"x200": SERIES[0], "x500": SERIES[1], "x1500": SERIES[2], "all": SERIES[3]}
NOMS_NIVEAUX = {"classe": "Classe", "ordre": "Ordre", "genre": "Genre", "espece": "Espèce"}
NOMS_MAG = {"x200": "×200", "x500": "×500", "x1500": "×1500", "all": "Les 3 ensemble"}


def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="-apple-system, Segoe UI, Inter, sans-serif", size=13, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=SERIES,
        margin=dict(l=10, r=10, t=78, b=10),
        title=dict(x=0, xanchor="left", y=0.985, yanchor="top", yref="container", font=dict(size=15)),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID,
                   title_font=dict(color=TEXT2), tickfont=dict(color=TEXT2)),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID,
                   title_font=dict(color=TEXT2), tickfont=dict(color=TEXT2)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=TEXT)),
        hoverlabel=dict(bgcolor="white", font_color=TEXT, bordercolor=GRID),
        bargap=0.25,
    )
    return t


pio.templates["nacre"] = _template()
pio.templates.default = "nacre"
