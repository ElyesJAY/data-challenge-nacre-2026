"""Palette et gabarit Plotly communs à toutes les pages.

Palette de référence validée (daltonisme) — la même que src/micro/figures.py.
Les teintes catégorielles s'attribuent dans l'ordre fixe, jamais recyclées.
Les couleurs de statut sont réservées aux verdicts (toujours avec icône + texte).
"""
import plotly.graph_objects as go
import plotly.io as pio

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, CHANCE, SURFACE = "#191919", "#666666", "#e6e6e6", "#9c9c9c", "#ffffff"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}
ETATS = {  # verdict -> (couleur de statut, icône)
    "Identifié": (STATUS["good"], "✅"),
    "Indéterminé": (STATUS["warning"], "⚠️"),
    "Hors domaine": (STATUS["critical"], "⛔"),
}

# Une couleur FIXE par entité (ne dépend jamais du rang ni du filtre)
CLASSE_COLORS = {"Bivalve": SERIES[0], "Gasteropode": SERIES[1]}
ORDRE_COLORS = {"Pteriida": SERIES[0], "Lepetellida": SERIES[1], "Trochida": SERIES[2],
                "Veneroida": SERIES[3], "Ostreida": SERIES[4], "Pectinida": SERIES[5],
                "Unionoida": SERIES[6]}
MAG_COLORS = {"x200": SERIES[0], "x500": SERIES[1], "x1500": SERIES[2], "all": SERIES[3]}
# Individus macro (lot20) : ind1..ind5 dans l'ordre fixe, ind6 (jury) en encre de texte
IND_COLORS = {1: SERIES[0], 2: SERIES[1], 3: SERIES[2], 4: SERIES[3], 5: SERIES[4], 6: TEXT}
IND_LABELS = {1: "ind1 · Bivalve · Ostreida", 2: "ind2 · Bivalve · Anomia",
              3: "ind3 · Gastéropode · Monodonta", 4: "ind4 · Gastéropode · Calliostoma",
              5: "ind5 · Gastéropode · Haliotis", 6: "ind6 · jury (inconnu)"}
NOMS_NIVEAUX = {"classe": "Classe", "ordre": "Ordre", "genre": "Genre", "espece": "Espèce"}
NOMS_MAG = {"x200": "×200", "x500": "×500", "x1500": "×1500", "all": "Les 3 ensemble"}


def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=13, color=TEXT),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=SERIES,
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
