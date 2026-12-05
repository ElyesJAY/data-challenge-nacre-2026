"""Analyse les individus mal prédits par le modèle couleur macro."""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
SIGNATURES = PROJECT / "data" / "macro_signatures.csv"
PIXELS = PROJECT / "data" / "macro_pixel_thresholds.csv"
OUTPUT_CSV = PROJECT / "data" / "macro_individus_mal_predits.csv"


def main():
    signatures = pd.read_csv(SIGNATURES)
    train = signatures[signatures["jeu"] == "train"]

    individuals = train[train["individu"].isin([4, 5])].copy()
    summaries = []

    for individu, group in individuals.groupby("individu"):
        summary = {
            "individu": int(individu),
            "classe_reelle": group["classe"].iloc[0],
            "luminosite_moyenne": group["luminosite_lineaire"].mean(),
            "luminosite_min": group["luminosite_lineaire"].min(),
            "luminosite_max": group["luminosite_lineaire"].max(),
            "saturation_moyenne": group["saturation_moyenne"].mean(),
            "teinte_moyenne": group["teinte_degres"].mean(),
            "pixels_exploitables_moyen": group["ratio_pixels_exploitables"].mean(),
        }

        bivalves = train[train["classe"] == "Bivalve"]
        gastropodes = train[train["classe"] == "Gasteropode"]

        metrics = ["luminosite_lineaire", "saturation_moyenne", "teinte_degres"]

        def distance_to_group(subject, group):
            distances = []
            for angle in subject["angle_illumination"]:
                s = subject[subject["angle_illumination"] == angle]
                g = group[group["angle_illumination"] == angle]
                if s.empty or g.empty:
                    continue

                for metric in metrics:
                    distance = abs(float(s[metric].iloc[0]) - float(g[metric].mean()))
                    distances.append(distance)
            return float(np.mean(distances))

        summary["distance_moyenne_bivalves"] = distance_to_group(group, bivalves)
        summary["distance_moyenne_gasteropodes"] = distance_to_group(group, gastropodes)
        summaries.append(summary)

    report = pd.DataFrame(summaries)

    if PIXELS.exists():
        pixels = pd.read_csv(PIXELS)
        report = report.merge(pixels, on="individu", how="left")

    report.to_csv(OUTPUT_CSV, index=False)

    print(report.to_string(index=False))
    print("Rapport :", OUTPUT_CSV)


if __name__ == "__main__":
    main()
