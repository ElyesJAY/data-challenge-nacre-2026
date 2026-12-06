"""Étape 9 — Approche NON SUPERVISÉE (question du sujet : « une approche non supervisée
serait-elle adaptée ? »).

Aucune étiquette n'est utilisée pour construire les groupes : on regarde ensuite seulement
si les groupes trouvés tout seuls correspondent à la taxonomie… ou aux tiroirs (lots).

    fiche moyenne de chaque coquillage (768 nombres, features déjà extraites)
        ├─► UMAP    : carte 2D (chaque point = un coquillage)
        ├─► KMeans  : tas faits sans étiquette -> comparés à la taxonomie (score ARI)
        └─► voisins : les 3 coquillages les plus proches de chacun (incohérences ?)

ARI (Adjusted Rand Index) : 1 = les tas correspondent parfaitement aux catégories,
0 = pas mieux que des tas faits au hasard.

Sorties :
  results/figures/micro_fig6_carte_umap.png
  results/figures/micro_fig7_clustering.png
  results/micro_non_supervise.csv          scores ARI
  results/micro_voisins.csv                3 plus proches voisins de chaque coquillage

    python -m src.micro.unsupervised
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import config
from src.micro.evaluate import load_features
from src.micro.figures import CHANCE, GRID, SERIES, TEXT, TEXT2

warnings.filterwarnings("ignore")

FEATURES = "vits14_colornorm_patches"
SEED = config.SEED
N_VOISINS = 3
OUT_FIG = config.RESULTS_DIR / "figures"


# ----------------------------------------------------------------- données
def fiches_par_coquillage():
    """Une fiche par coquillage = moyenne des fiches de toutes ses images (train + jury)."""
    df, X = load_features([FEATURES])
    df["_i"] = np.arange(len(df))
    meta = df.groupby("individu_id").agg(
        split=("split", "first"), lot=("lot", "first"),
        classe=("classe", "first"), ordre=("ordre", "first"),
        genre=("genre", "first"), idx=("_i", list)).reset_index()
    F = np.stack([X[i].mean(0) for i in meta["idx"]])
    meta = meta.drop(columns="idx")
    meta["lot"] = meta["lot"].map(lambda l: f"lot{int(l):02d}")

    # Règle « le jury n'ajuste rien » : l'échelle est apprise sur l'entraînement seulement, puis appliquée telle quelle aux coquillages du jury.
    tr = (meta["split"] == "train").values
    return meta, StandardScaler().fit(F[tr]).transform(F)


# ----------------------------------------------------------------- 1. clustering
def scores_clustering(meta, F):
    """KMeans sans étiquette (sur les coquillages d'entraînement), k = nb de catégories."""
    tr = (meta["split"] == "train").values
    rows = []
    for ref in ["classe", "ordre", "genre", "lot"]:
        m = tr & meta[ref].notna().values
        y = meta.loc[m, ref].values
        k = len(set(y))
        tas = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(F[m])
        rows.append({"reference": ref, "n_coquillages": int(m.sum()), "k_tas": k,
                     "ari": round(adjusted_rand_score(y, tas), 3)})
        if ref in ("classe", "ordre"):
            tab = pd.crosstab(pd.Series(y, name=ref), pd.Series(tas, name="tas"))
            print(f"\n[{ref}] tas trouvés sans étiquette (lignes = vraie catégorie) :")
            print("   " + tab.to_string().replace("\n", "\n   "))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- 2. voisins
def plus_proches_voisins(meta, F):
    """Pour chaque coquillage : ses N_VOISINS plus proches coquillages d'entraînement."""
    tr = np.where(meta["split"] == "train")[0]
    D = np.linalg.norm(F[:, None, :] - F[None, tr, :], axis=2)
    rows = []
    for i, r in meta.iterrows():
        order = [j for j in np.argsort(D[i]) if tr[j] != i][:N_VOISINS]
        v = meta.iloc[tr[order]]
        rows.append({"individu_id": r.individu_id, "split": r.split, "ordre": r.ordre,
                     **{f"voisin{n+1}": f"{x.individu_id} ({x.ordre})"
                        for n, x in enumerate(v.itertuples())},
                     "voisin1_meme_ordre": v.iloc[0].ordre == r.ordre if r.split == "train" else None,
                     "voisin1_meme_lot": v.iloc[0].lot == r.lot})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- 3. figures
def carte_umap(meta, F):
    import umap
    # Carte apprise sur l'entraînement seulement, le jury y est PROJETÉ
    tr_mask = (meta["split"] == "train").values
    reducer = umap.UMAP(n_neighbors=8, min_dist=0.3, random_state=SEED).fit(F[tr_mask])
    xy = reducer.transform(F)
    xy[tr_mask] = reducer.embedding_
    meta = meta.assign(x=xy[:, 0], y=xy[:, 1])
    meta.to_csv(config.RESULTS_DIR / "micro_umap.csv", index=False)
    tr, te = meta[meta.split == "train"], meta[meta.split == "test"]

    # ordre : 4 couleurs pour les 4 ordres principaux, gris pour les ordres à 1 coquillage
    top = tr["ordre"].value_counts().index[:4].tolist()
    autres = sorted(set(tr["ordre"]) - set(top))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = [("classe", "Par classe", sorted(tr["classe"].unique())),
              ("ordre", "Par ordre", top), ("lot", "Par tiroir (lot)", None)]
    for ax, (col, titre, cats) in zip(axes, panels):
        if col == "lot":                       # trop de lots pour des couleurs : on écrit le numéro
            ax.scatter(tr.x, tr.y, s=70, color="#c9c9c9", edgecolor="white", linewidth=1.5, zorder=2)
            for r in tr.itertuples():
                ax.annotate(r.lot[3:], (r.x, r.y), fontsize=7.5, color=TEXT, ha="center",
                            va="center", zorder=3)
        else:
            for c, cat in enumerate(cats):
                s = tr[tr[col] == cat]
                ax.scatter(s.x, s.y, s=70, color=SERIES[c], edgecolor="white", linewidth=1.5,
                           label=f"{cat} ({len(s)})", zorder=2)
            if col == "ordre" and autres:
                s = tr[tr[col].isin(autres)]
                ax.scatter(s.x, s.y, s=70, color=CHANCE, edgecolor="white", linewidth=1.5,
                           label="Autres : " + ", ".join(autres), zorder=2)
                for r in s.itertuples():
                    ax.annotate(r.ordre, (r.x, r.y), xytext=(5, -9), textcoords="offset points",
                                fontsize=6.5, color=TEXT2)
        # coquillages du lot 20 étiquetés Trochida : cas suspect repéré par le supervisé
        for r in tr[(tr.lot == "lot20") & (tr.ordre == "Trochida")].itertuples():
            ax.annotate(r.individu_id, (r.x, r.y), xytext=(6, 6), textcoords="offset points",
                        fontsize=7, color=TEXT, fontweight="bold")
        # coquillages du jury : étoiles creuses, sans couleur (on ne connaît pas leur réponse)
        ax.scatter(te.x, te.y, s=150, marker="*", facecolor="white", edgecolor=TEXT,
                   linewidth=1.2, label="Jury (sans étiquette)", zorder=4)
        for r in te.itertuples():
            ax.annotate(r.individu_id, (r.x, r.y), xytext=(6, -10), textcoords="offset points",
                        fontsize=6.5, color=TEXT2)
        ax.set_title(titre, loc="left", fontsize=10, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.02),
                  ncol=2)
    fig.suptitle("Carte des coquillages construite SANS étiquettes (UMAP) — "
                 "deux points proches = nacres qui se ressemblent", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout()
    path = OUT_FIG / "micro_fig6_carte_umap.png"
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)
    print("✅", path)


def barres_clustering(scores):
    noms = {"classe": "Classe", "ordre": "Ordre", "genre": "Genre", "lot": "Tiroir (lot)"}
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(scores))
    colors = [SERIES[0]] * 3 + [CHANCE]
    ax.bar(x, scores["ari"], 0.6, color=colors, zorder=2)
    for xi, r in zip(x, scores.itertuples()):
        ax.text(xi, r.ari + 0.02, f"{r.ari:.2f}", ha="center", fontsize=9, color=TEXT)
        ax.text(xi, -0.07, f"{r.k_tas} tas, {r.n_coquillages} coq.", ha="center",
                fontsize=7, color=TEXT2)
    ax.axhline(0, color=TEXT2, linewidth=0.8)
    ax.set_xticks(x, [noms[r] for r in scores["reference"]])
    ax.tick_params(axis="x", pad=14)
    ax.set_ylim(-0.1, 1.05)
    ax.set_ylabel("ARI (1 = tas parfaits, 0 = hasard)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_title("Les tas faits sans étiquette retrouvent-ils la biologie ?",
                 loc="left", fontsize=11, fontweight="bold")
    path = OUT_FIG / "micro_fig7_clustering.png"
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)
    print("✅", path)


# ----------------------------------------------------------------- main
def main():
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    meta, F = fiches_par_coquillage()
    print(f"Non supervisé — {len(meta)} coquillages ({(meta.split == 'train').sum()} entraînement, "
          f"{(meta.split == 'test').sum()} jury), features {FEATURES}")

    scores = scores_clustering(meta, F)
    print("\nScores ARI (KMeans sans étiquette vs vraie catégorie) :")
    print("   " + scores.to_string(index=False).replace("\n", "\n   "))
    scores.to_csv(config.RESULTS_DIR / "micro_non_supervise.csv", index=False)

    voisins = plus_proches_voisins(meta, F)
    voisins.to_csv(config.RESULTS_DIR / "micro_voisins.csv", index=False)
    t = voisins[voisins.split == "train"]
    print(f"\nPlus proche voisin du même ordre : {t.voisin1_meme_ordre.mean():.0%} "
          f"| du même tiroir : {t.voisin1_meme_lot.mean():.0%}")
    print("\nVoisins des cas à regarder (lot 20 + jury) :")
    cas = voisins[(voisins.individu_id.str.startswith("lot20")) | (voisins.split == "test")]
    for r in cas.itertuples():
        print(f"   {r.individu_id:11s} [{r.ordre if isinstance(r.ordre, str) else 'jury'}] "
              f"→ {r.voisin1} | {r.voisin2} | {r.voisin3}")

    carte_umap(meta, F)
    barres_clustering(scores)
    print("\n✅ Scores → results/micro_non_supervise.csv | voisins → results/micro_voisins.csv")


if __name__ == "__main__":
    main()
