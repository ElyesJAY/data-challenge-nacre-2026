"""Phase 4 (fin) : qualité des caractéristiques SANS étiquettes.

1. Stabilité : pour chaque variable, rapport  variance ENTRE individus / variance DANS un individu
   (entre ses 4 blocs spatiaux), calculé sur les 5 individus d'entraînement seulement.
   Rapport < 1 : la variable bouge plus à l'intérieur d'une coquille qu'entre coquilles -> bruit.
2. Ressemblances non supervisées : distances entre individus par famille (standardisation apprise
   sur les blocs des 5 individus d'entraînement), + ACP des blocs (ajustée sur l'entraînement,
   ind6 projeté).

Exécution :  python -m src.macro.analyse_features_macro
Sorties   :  results/figures/macro/features_stabilite_distances.png, results/macro_stabilite.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.macro.features_macro import COLORS  # noqa: E402
from src.macro.tables_macro import TAXO, all_tables  # noqa: E402

FIG = config.RESULTS_DIR / "figures" / "macro"
TRAIN = [1, 2, 3, 4, 5]
SHORT = {1: "1 Biv·Ostreida", 2: "2 Biv·Anomia", 3: "3 Gas·Monodonta", 4: "4 Gas·Calliostoma",
         5: "5 Gas·Haliotis", 6: "6 jury"}


def stability(df: pd.DataFrame) -> pd.Series:
    b = df[df.index.get_level_values("bloc") != "tout"]
    b = b[b.index.get_level_values("individu").isin(TRAIN)]
    means = b.groupby(level="individu").mean()
    within = b.groupby(level="individu").var(ddof=1).mean()
    between = means.var(ddof=1)
    return (between / within.replace(0, np.nan)).replace([np.inf], np.nan)


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    b = df[(df.index.get_level_values("bloc") != "tout") & df.index.get_level_values("individu").isin(TRAIN)]
    mu, sd = b.mean(), b.std(ddof=0).replace(0, 1)
    return ((df - mu) / sd).fillna(0.0)


def distances(df: pd.DataFrame, cosine: bool) -> pd.DataFrame:
    tout = df.xs("tout", level="bloc")
    X = tout.values
    if cosine:
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        D = 1 - Xn @ Xn.T
    else:
        Z = standardize(df).xs("tout", level="bloc").values
        D = np.sqrt(((Z[:, None] - Z[None]) ** 2).mean(-1))
    return pd.DataFrame(D, index=tout.index, columns=tout.index)


def main() -> None:
    tabs = all_tables()
    rows = []
    for fam, df in tabs.items():
        r = stability(df).dropna()
        rows.append(dict(famille=fam, n_variables=df.shape[1], rapport_median=r.median(),
                         part_variables_rapport_sup_4=(r > 4).mean(), part_rapport_inf_1=(r < 1).mean()))
    stab = pd.DataFrame(rows)
    stab.to_csv(config.RESULTS_DIR / "macro_stabilite.csv", index=False)
    print("Stabilité (variance entre individus / variance entre blocs d'un même individu) :")
    print(stab.round(3).to_string(index=False))

    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    for k, (fam, df) in enumerate(tabs.items()):
        D = distances(df, cosine=(fam == "dinov2"))
        ax = axes[0, k]
        im = ax.imshow(D.values, cmap="viridis_r")
        lab = [SHORT[i] for i in D.index]
        ax.set_xticks(range(len(lab)), lab, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(lab)), lab, fontsize=8)
        for i in range(len(lab)):
            for j in range(len(lab)):
                ax.text(j, i, f"{D.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="w" if D.values[i, j] > D.values.max() * .5 else "k")
        ax.set_title(f"{fam} : distance entre individus" + (" (cosinus)" if fam == "dinov2" else " (z-score)"))
        fig.colorbar(im, ax=ax, fraction=.046)
        nn = {i: D.loc[i].drop(i).idxmin() for i in D.index}
        print(f"\n{fam} — plus proche voisin :", {SHORT[i]: SHORT[j] for i, j in nn.items()})

        # ACP des blocs : ajustée sur les blocs des individus d'entraînement, ind6 projeté
        Z = standardize(df)
        blocs = Z[Z.index.get_level_values("bloc") != "tout"]
        tr = blocs[blocs.index.get_level_values("individu").isin(TRAIN)]
        pca = PCA(2, random_state=config.SEED).fit(tr.values)
        P = pca.transform(blocs.values)
        ax = axes[1, k]
        for ind in range(1, 7):
            sel = blocs.index.get_level_values("individu") == ind
            marker = "o" if ind not in TAXO.index or TAXO.loc[ind, "classe"] == "Gasteropode" else "s"
            if ind == 6:
                marker = "*"
            ax.scatter(P[sel, 0], P[sel, 1], color=COLORS[ind], marker=marker, s=120 if ind == 6 else 60,
                       label=SHORT[ind], edgecolor="k", linewidth=.5)
        ax.set_title(f"{fam} : ACP des blocs (variance expliquée "
                     f"{pca.explained_variance_ratio_[:2].sum():.0%})")
        ax.grid(alpha=.3)
        if k == 0:
            ax.legend(fontsize=8, title="■ bivalve  ● gastéropode  ★ jury", title_fontsize=8)
    fig.suptitle("Caractéristiques macro — ressemblances SANS étiquettes (4 blocs spatiaux par individu ; "
                 "ACP ajustée sur ind1–5, ind6 projeté)", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "features_stabilite_distances.png", dpi=85)
    plt.close(fig)


if __name__ == "__main__":
    main()
