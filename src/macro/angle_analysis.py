"""Analyse les angles les plus utiles à partir des signatures macro."""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
SIGNATURE_CSV = PROJECT / "data" / "macro_signatures.csv"
OUTPUT_CSV = PROJECT / "data" / "macro_angles_analysis.csv"

METRIC_COLUMNS = [
    "luminosite_lineaire",
    "saturation_moyenne",
    "teinte_degres",
]


def circular_distance(degrees_a, degrees_b):
    """Distance angulaire minimale entre deux teintes."""
    difference = np.abs(degrees_a - degrees_b) % 360.0
    return np.minimum(difference, 360.0 - difference)


def standardize_signatures(df):
    """Standardise chaque métrique avec les individus d'entraînement uniquement."""
    train = df[df["jeu"] == "train"].copy()

    standardized = df.copy()
    for column in METRIC_COLUMNS:
        mean = train[column].mean()
        std = train[column].std(ddof=0)
        standardized[column + "_standardisee"] = (
            (standardized[column] - mean) / std if std > 0 else 0.0
        )

    return standardized


def analyze_angles(df):
    standardized = standardize_signatures(df)
    train = standardized[standardized["jeu"] == "train"].copy()

    records = []
    for angle, group in train.groupby("angle_illumination"):
        metric_distance = 0.0

        for _, row in group.iterrows():
            for _, other in group.iterrows():
                if row["individu"] >= other["individu"]:
                    continue

                for column in METRIC_COLUMNS:
                    if column == "teinte_degres":
                        distance = circular_distance(
                            row[column],
                            other[column],
                        )
                        # Convertit en écart standardisé circulaire simple.
                        hue_std = train[column].std(ddof=0)
                        metric_distance += distance / hue_std
                    else:
                        standard_column = column + "_standardisee"
                        metric_distance += abs(
                            row[standard_column] - other[standard_column]
                        )

        bivalves = group[group["classe"] == "Bivalve"]
        gastropodes = group[group["classe"] == "Gasteropode"]

        class_distance = 0.0
        if not bivalves.empty and not gastropodes.empty:
            for _, bivalve in bivalves.iterrows():
                for _, gastropode in gastropodes.iterrows():
                    for column in METRIC_COLUMNS:
                        if column == "teinte_degres":
                            distance = circular_distance(
                                bivalve[column],
                                gastropode[column],
                            )
                            hue_std = train[column].std(ddof=0)
                            class_distance += distance / hue_std
                        else:
                            standard_column = column + "_standardisee"
                            class_distance += abs(
                                bivalve[standard_column]
                                - gastropode[standard_column]
                            )

        records.append({
            "angle_illumination": float(angle),
            "ecart_total_individus": float(metric_distance),
            "ecart_total_classes": float(class_distance),
        })

    result = pd.DataFrame(records).sort_values(
        "ecart_total_classes",
        ascending=False,
    )

    result["rang_classe"] = np.arange(1, len(result) + 1)
    result.to_csv(OUTPUT_CSV, index=False)

    print("Classement des angles pour séparer les classes :")
    print(result.to_string(index=False))
    print("\nFichier :", OUTPUT_CSV)


def main():
    df = pd.read_csv(SIGNATURE_CSV)
    train = df[df["jeu"] == "train"].copy()

    if len(train) == 0:
        raise ValueError("Aucune signature d'entraînement disponible")

    analyze_angles(df)


if __name__ == "__main__":
    main()
