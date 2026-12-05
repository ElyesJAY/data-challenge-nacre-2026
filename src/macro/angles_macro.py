"""Phase 6 : quels angles (et quels temps de pose) garder ? — sans étiquette taxonomique, ind1-5 seulement.

Pourquoi pas la précision Bivalve/Gastéropode ? Elle est au niveau du hasard (Phase 5) : choisir des
angles avec elle reviendrait à choisir du bruit. On utilise une tâche intermédiaire mesurable :

A. RECONNAISSANCE DE L'INDIVIDU : un bloc spatial (4 par coquille) est-il attribué à la bonne coquille
   parmi 5 (hasard 20 %) ? Caractéristiques recalculées pour chaque sous-ensemble d'angles
   (signature par angle + descripteurs pixel par pixel). Centroïde le plus proche, standardisation
   ajustée dans le pli. Validation : bloc k de chaque individu caché (4 plis).
   Sélection IMBRIQUÉE : pour chaque pli externe, le meilleur sous-ensemble de k angles est choisi
   avec les 3 autres blocs seulement (plis internes), puis évalué sur le bloc caché.
B. REDONDANCE : corrélation pixel par pixel de ln Y entre angles (moyenne sur les individus).
C. TEMPS DE POSE : pour chaque série, nombre minimal de poses couvrant 95 % des pixels de nacre
   avec au moins une pose bien exposée (algorithme glouton).

Exécution :  python -m src.macro.angles_macro          (~3-5 min)
Sorties   :  results/macro_angles_*.csv, results/figures/macro/angles_*.png
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.macro.calibrate_macro import hat  # noqa: E402
from src.macro.features_macro import ANGLES, SAT_COLORE, WHITE_UV, load_individual, spatial_blocks  # noqa: E402

TRAIN = [1, 2, 3, 4, 5]
K_MAX = 5
STRIDE = 2            # sous-échantillonnage des pixels (vitesse)
RES = config.RESULTS_DIR
FIG = RES / "figures" / "macro"
CACHE = config.CACHE_DIR / "macro"


# ------------------------------------------------------------------ données pixel par pixel
def load_pixels() -> dict:
    out = {}
    for ind in TRAIN:
        mask, data = load_individual(ind)
        blocks = spatial_blocks(mask)
        sub = np.zeros_like(mask)
        sub[::STRIDE, ::STRIDE] = True
        sel = mask & sub
        out[ind] = dict(
            bloc=blocks[sel],
            lnY=np.stack([data[a]["lnY"][sel] for a in ANGLES]).astype(np.float32),
            u=np.stack([data[a]["u"][sel] for a in ANGLES]).astype(np.float32),
            v=np.stack([data[a]["v"][sel] for a in ANGLES]).astype(np.float32),
            ok=np.stack([data[a]["ok"][sel] for a in ANGLES]),
        )
    return out


def subset_features(px: dict, subset: tuple[int, ...]) -> pd.DataFrame:
    """Une ligne par (individu, bloc) ; colonnes = caractéristiques du sous-ensemble d'angles."""
    ai = [ANGLES.index(a) for a in subset]
    rows = []
    for ind, d in px.items():
        Y, U, V, O = d["lnY"][ai], d["u"][ai], d["v"][ai], d["ok"][ai]
        good = O.all(0)
        for b in range(4):
            s = good & (d["bloc"] == b)
            if s.sum() < 30:
                continue
            y, u, v = Y[:, s], U[:, s], V[:, s]
            sat = np.hypot(u - WHITE_UV[0], v - WHITE_UV[1])
            med = np.median(y, 1)
            f = {}
            for j, a in enumerate(subset):
                f[f"lnY_rel_{a}"] = med[j] - med.max()
                f[f"sat_p90_{a}"] = np.percentile(sat[j], 90)
                f[f"frac_col_{a}"] = (sat[j] > SAT_COLORE).mean()
                f[f"u_{a}"] = u[j].mean()
                f[f"v_{a}"] = v[j].mean()
            if len(subset) >= 2:
                travel = np.sqrt(u.var(0) + v.var(0))
                contrast = y.max(0) - np.median(y, 0)
                f.update(depl_med=np.median(travel), depl_p90=np.percentile(travel, 90),
                         contraste_med=np.median(contrast), contraste_p90=np.percentile(contrast, 90))
            rows.append({"individu": ind, "bloc": b, **f})
    return pd.DataFrame(rows).set_index(["individu", "bloc"])


def reid_accuracy(F: pd.DataFrame, train_blocks: list[int], test_blocks: list[int]) -> float:
    """Centroïde le plus proche : bloc de test -> individu. Standardisation sur les blocs d'entraînement."""
    b = F.index.get_level_values("bloc")
    tr, te = F[b.isin(train_blocks)], F[b.isin(test_blocks)]
    if te.empty:
        return np.nan
    mu, sd = tr.mean(), tr.std(ddof=0).replace(0, 1)
    Ztr, Zte = (tr - mu) / sd, (te - mu) / sd
    cent = Ztr.groupby(level="individu").mean()
    d = ((Zte.values[:, None, :] - cent.values[None]) ** 2).sum(-1)
    pred = cent.index.values[d.argmin(1)]
    return float((pred == te.index.get_level_values("individu").values).mean())


# ------------------------------------------------------------------ A. sélection imbriquée
def analyse_subsets(px: dict):
    subsets = [s for k in range(1, K_MAX + 1) for s in combinations(ANGLES, k)]
    subsets.append(tuple(ANGLES))
    print(f"Calcul des caractéristiques pour {len(subsets)} sous-ensembles d'angles...", flush=True)
    feats = {s: subset_features(px, s) for s in subsets}

    # descriptif (NON imbriqué) : précision moyenne sur les 4 plis pour chaque sous-ensemble
    desc = []
    for s, F in feats.items():
        accs = [reid_accuracy(F, [x for x in range(4) if x != b], [b]) for b in range(4)]
        desc.append(dict(angles=",".join(map(str, s)), k=len(s), precision_moy=np.nanmean(accs)))
    desc = pd.DataFrame(desc)

    # imbriqué : pour chaque k, choix sur 3 blocs, évaluation sur le 4e
    nested = []
    for k in range(1, K_MAX + 1):
        cands = [s for s in subsets if len(s) == k]
        for outer in range(4):
            inner_blocks = [x for x in range(4) if x != outer]
            scores = []
            for s in cands:
                inner = [reid_accuracy(feats[s], [x for x in inner_blocks if x != ib], [ib]) for ib in inner_blocks]
                scores.append(np.nanmean(inner))
            # Audit : le score interne est grossier (pas de 1/15) -> souvent 3 à 13 sous-ensembles
            # ex aequo. np.argmax prenait le 1er dans l'ordre lexicographique, donc favorisait 0°.
            # On évalue TOUS les ex aequo et on moyenne : espérance d'un départage au hasard.
            scores = np.array(scores)
            tied = [cands[i] for i in np.flatnonzero(scores >= np.nanmax(scores) - 1e-12)]
            accs = [reid_accuracy(feats[s], inner_blocks, [outer]) for s in tied]
            freq = {a: np.mean([a in s for s in tied]) for a in ANGLES}
            nested.append(dict(k=k, pli=outer, n_ex_aequo=len(tied),
                               angles_choisis=" / ".join(",".join(map(str, s)) for s in tied[:4])
                               + (" / ..." if len(tied) > 4 else ""),
                               angles_frequents=",".join(str(a) for a, f in freq.items() if f >= 0.5),
                               precision_interne=float(np.nanmax(scores)),
                               precision_externe=float(np.nanmean(accs))))
    full = tuple(ANGLES)
    ref = [reid_accuracy(feats[full], [x for x in range(4) if x != b], [b]) for b in range(4)]
    return desc, pd.DataFrame(nested), float(np.mean(ref))


# ------------------------------------------------------------------ B. redondance entre angles
def redundancy(px: dict) -> pd.DataFrame:
    mats = []
    for d in px.values():
        good = d["ok"].all(0)
        mats.append(np.corrcoef(d["lnY"][:, good]))
    return pd.DataFrame(np.mean(mats, 0), index=ANGLES, columns=ANGLES)


# ------------------------------------------------------------------ C. temps de pose
def exposure_needs() -> pd.DataFrame:
    index = pd.read_csv(CACHE / "index_macro.csv")
    index = index[index["lisible"] & (index["jeu"] == "train")]
    rows = []
    for (ind, ang), g in index.groupby(["individu", "angle_illumination"]):
        mask = cv2.imread(str(CACHE / f"mask_ind{ind}.png"), 0) > 0
        g = g.sort_values("t")
        good = np.stack([hat(np.asarray(Image.open(p))[mask]).min(-1) > 0.3 for p in g["cache_path"]])
        reachable = good.any(0)
        covered = np.zeros(good.shape[1], bool)
        chosen = []
        while covered[reachable].mean() < 0.95 and len(chosen) < len(g):
            gain = [(good[j] & ~covered).sum() if j not in chosen else -1 for j in range(len(g))]
            j = int(np.argmax(gain))
            chosen.append(j)
            covered |= good[j]
        ev = np.log2(g["t"].values / g["ouverture"].values ** 2)
        rows.append(dict(individu=ind, angle=ang, poses_disponibles=len(g), poses_necessaires=len(chosen),
                         ecart_IL_necessaire=float(np.ptp(ev[chosen])) if chosen else 0.0,
                         ecart_IL_disponible=float(np.ptp(ev)),
                         couverture_max=float(reachable.mean()),
                         poses_gardees=", ".join(g["vitesse_obturation_(s)"].values[sorted(chosen)])))
    return pd.DataFrame(rows)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    px = load_pixels()
    desc, nested, ref = analyse_subsets(px)
    red = redundancy(px)
    expo = exposure_needs()
    desc.to_csv(RES / "macro_angles_sous_ensembles.csv", index=False)
    nested.to_csv(RES / "macro_angles_selection_imbriquee.csv", index=False)
    red.to_csv(RES / "macro_angles_redondance.csv")
    expo.to_csv(RES / "macro_temps_de_pose.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"\nRéférence 10 angles : reconnaissance de l'individu = {ref:.0%} (hasard 20 %)")
    print("\n=== Sélection IMBRIQUÉE (choix sur 3 blocs, test sur le 4e) ===")
    agg = nested.groupby("k").agg(precision_externe=("precision_externe", "mean"),
                                  ex_aequo=("n_ex_aequo", "mean"),
                                  angles_frequents=("angles_frequents", lambda s: " | ".join(s)))
    print(agg.round(3).to_string())
    print("\n=== Meilleurs sous-ensembles (descriptif, NON imbriqué : optimiste) ===")
    for k in (2, 3, 4):
        print(f"k={k}:", desc[desc.k == k].nlargest(5, "precision_moy")[["angles", "precision_moy"]].round(3).values.tolist())
    print("\nFréquence de chaque angle dans les 10 % meilleurs sous-ensembles à 3 angles :")
    top3 = desc[desc.k == 3].nlargest(12, "precision_moy")["angles"]
    print({a: int(sum(str(a) in s.split(",") for s in top3)) for a in ANGLES})
    print("\n=== Redondance : corrélation pixel par pixel de ln Y entre angles voisins ===")
    print({f"{a}-{a + 10}": round(red.loc[a, a + 10], 3) for a in ANGLES[:-1]})
    print("\n=== Temps de pose : poses nécessaires pour couvrir 95 % de la nacre ===")
    print(expo.groupby("individu")[["poses_disponibles", "poses_necessaires", "ecart_IL_necessaire"]].mean().round(2).to_string())
    print("total poses disponibles :", expo.poses_disponibles.sum(), "| nécessaires :", expo.poses_necessaires.sum())
    plot(desc, nested, ref, red, expo)


def plot(desc, nested, ref, red, expo) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    ax = axes[0]
    ks = range(1, K_MAX + 1)
    ax.plot(ks, [desc[desc.k == k].precision_moy.max() for k in ks], "s--", color="#999",
            label="meilleur sous-ensemble (non imbriqué, optimiste)")
    ax.plot(ks, [desc[desc.k == k].precision_moy.median() for k in ks], "o:", color="#79c",
            label="sous-ensemble médian (au hasard)")
    ax.plot(ks, nested.groupby("k").precision_externe.mean().values, "o-", color="#d62728", lw=2.5,
            label="sélection IMBRIQUÉE (estimation honnête)")
    ax.axhline(ref, color="k", lw=1.5, label=f"10 angles ({ref:.0%})")
    ax.axhline(0.2, color="k", ls=":", lw=1, label="hasard (20 %)")
    ax.set_xlabel("nombre d'angles")
    ax.set_ylabel("reconnaissance de l'individu (bloc caché)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Combien d'angles faut-il ? (ind1–5, 4 blocs par individu)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    ax = axes[1]
    im = ax.imshow(red.values, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(10), [f"{a}°" for a in ANGLES])
    ax.set_yticks(range(10), [f"{a}°" for a in ANGLES])
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{red.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="w" if red.values[i, j] < .6 else "k")
    ax.set_title("Redondance : corrélation pixel par pixel de ln Y entre angles")
    fig.colorbar(im, ax=ax, fraction=.046)

    ax = axes[2]
    piv = expo.pivot_table(index="individu", columns="angle", values="poses_necessaires")
    avail = expo.pivot_table(index="individu", columns="angle", values="poses_disponibles")
    im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=6)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{int(piv.values[i, j])}/{int(avail.values[i, j])}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(piv.shape[1]), [f"{int(a)}°" for a in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [f"ind{i}" for i in piv.index])
    ax.set_title("Temps de pose : poses nécessaires / disponibles\n(couvrir 95 % de la nacre avec ≥ 1 pose bien exposée)")
    fig.tight_layout()
    fig.savefig(FIG / "angles_et_poses.png", dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    main()
