"""Étape 8 — Figures pour les slides, construites à partir de results/micro_resultats.csv.

  fig1_niveaux.png        jusqu'à quel niveau taxonomique ? (modèle retenu)
  fig2_grossissements.png quel grossissement ? (question du porteur)
  fig3_lot_vs_individu.png pourquoi valider par lot (biais de lot)
  fig4_approches.png      référence vs couleur normalisée + patches vs gris
  fig5_vote.png           apport du vote par coquillage

Chaque barre : balanced accuracy par coquillage, barre d'erreur = IC95 (bootstrap),
trait pointillé = niveau hasard, étiquette = coquillages bien classés / total.

    python -m src.micro.figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

MAIN = "vits14_colornorm_patches"
LEVEL_NAMES = {"classe": "Classe", "ordre": "Ordre", "genre": "Genre", "espece": "Espèce"}
# Palette catégorielle validée (ordre fixe) + encres de texte
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID, CHANCE = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
KEYS = ["features", "unite", "grossissement", "cv", "niveau"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})


def load():
    d = pd.read_csv(config.RESULTS_DIR / "micro_resultats.csv")
    return d.drop_duplicates(KEYS, keep="last")


def pick(d, levels, **filtres):
    q = d.copy()
    for k, v in filtres.items():
        q = q[q[k] == v]
    return q.set_index("niveau").reindex(levels)


def grouped_bars(ax, levels, series, title, ylabel="Balanced accuracy (par coquillage)"):
    """series : liste de (nom, DataFrame indexé par niveau). Barres groupées par niveau."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(levels))
    for i, (name, s) in enumerate(series):
        pos = x - 0.4 + width * (i + 0.5)
        vals = s["balanced_acc"].values.astype(float)
        lo = vals - s["ic95_bas"].values.astype(float)
        hi = s["ic95_haut"].values.astype(float) - vals
        ok = ~np.isnan(vals)
        ax.bar(pos[ok], vals[ok], width * 0.88, color=SERIES[i], label=name, zorder=2)
        err = ok & ((lo + hi) > 0)                      # pas de barre d'erreur vide
        ax.errorbar(pos[err], vals[err], yerr=[lo[err], hi[err]], fmt="none",
                    ecolor=TEXT2, elinewidth=1, capsize=3, zorder=3)
        # niveau hasard propre à chaque barre (il dépend du nombre de catégories testées)
        for p, c, v in zip(pos, s["hasard"].values.astype(float), vals):
            if not np.isnan(c) and not np.isnan(v):
                ax.hlines(c, p - width * 0.5, p + width * 0.5, colors=CHANCE,
                          linestyles="--", linewidth=1.4, zorder=4)
        for p, v, row in zip(pos, vals, s.itertuples()):
            if np.isnan(v):
                ax.text(p, 0.03, "non\ntestable", ha="center", va="bottom", fontsize=7, color=TEXT2)
            elif not pd.isna(row.bien_classes):
                ax.text(p, 0.02, f"{int(row.bien_classes)}/{int(row.n_coquillages)}",
                        ha="center", va="bottom", fontsize=7.5, color="white", fontweight="bold")
    ax.plot([], [], ls="--", color=CHANCE, label="Hasard")
    ax.set_xticks(x, [LEVEL_NAMES[l] for l in levels])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              ncol=min(n + 1, 3))                       # légende sous le graphique


def save(fig, out, name):
    path = out / f"micro_{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("✅", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=config.RESULTS_DIR / "figures")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    d = load()
    L3 = ["classe", "ordre", "genre"]
    base = dict(features=MAIN, unite="image", grossissement="all", cv="lot")

    # 1. Niveaux taxonomiques
    s = pick(d, L3, **base)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    grouped_bars(ax, L3, [("Modèle retenu", s)],
                 f"Classe {s.loc['classe','balanced_acc']:.0%}, ordre {s.loc['ordre','balanced_acc']:.0%}, "
                 f"genre {s.loc['genre','balanced_acc']:.0%}\nsur des tiroirs (lots) jamais vus")
    save(fig, out, "fig1_niveaux")

    # 2. Grossissements
    fig, ax = plt.subplots(figsize=(8, 4))
    series = [(f"×{m[1:]}" if m != "all" else "Les 3 ensemble",
               pick(d, L3, **{**base, "grossissement": m})) for m in ["x200", "x500", "x1500", "all"]]
    grouped_bars(ax, L3, series, "Le ×200 seul suffit pour la classe et le genre")
    save(fig, out, "fig2_grossissements")

    # 3. Lot vs individu
    L4 = ["classe", "ordre", "genre", "espece"]
    fig, ax = plt.subplots(figsize=(8, 4))
    grouped_bars(ax, L4, [("Test par tiroir (lot caché) — honnête", pick(d, L4, **base)),
                          ("Test par coquillage — trop optimiste",
                           pick(d, L4, **{**base, "cv": "individu"}))],
                 "Sans tester par tiroir, les scores seraient surestimés")
    save(fig, out, "fig3_lot_vs_individu")

    # 4. Approches
    fig, ax = plt.subplots(figsize=(8, 4))
    grouped_bars(ax, L3, [("Référence (image brute)", pick(d, L3, **{**base, "features": "vits14_global"})),
                          ("Couleur normalisée + patches", pick(d, L3, **base)),
                          ("Niveaux de gris", pick(d, L3, **{**base, "features": "vits14_gray"}))],
                 "Corriger l'éclairage ne coûte rien ; retirer la couleur fait baisser le score")
    save(fig, out, "fig4_approches")

    # 5. Vote par coquillage
    s = pick(d, L3, **base)
    img = s.copy()
    img["balanced_acc"] = img["precision_image"]
    img["ic95_bas"] = img["ic95_haut"] = img["precision_image"]
    img["bien_classes"] = np.nan
    fig, ax = plt.subplots(figsize=(6.5, 4))
    grouped_bars(ax, L3, [("Une seule photo", img), ("Vote de toutes les photos du coquillage", s)],
                 "Faire voter toutes les photos d'un coquillage\ncorrige la plupart des erreurs",
                 ylabel="Score")
    save(fig, out, "fig5_vote")


if __name__ == "__main__":
    main()
