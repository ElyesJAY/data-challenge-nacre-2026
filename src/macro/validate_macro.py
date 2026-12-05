"""Validation Leave-One-Individual-Out du modèle de classe macro."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


PROJECT = Path(__file__).resolve().parents[2]
SIGNATURE_CSV = PROJECT / "data" / "macro_signatures.csv"
OUTPUT_CSV = PROJECT / "data" / "macro_validation.csv"

TOP_THREE = [50.0, 40.0, 30.0]
TOP_FIVE = [50.0, 40.0, 30.0, 0.0, 60.0]
TOP_SIX = [50.0, 40.0, 30.0, 0.0, 60.0, 20.0]
TOP_SEVEN = [50.0, 40.0, 30.0, 0.0, 60.0, 20.0, 10.0]
TOP_EIGHT = [50.0, 40.0, 30.0, 0.0, 60.0, 20.0, 10.0, 90.0]
TOP_NINE = [50.0, 40.0, 30.0, 0.0, 60.0, 20.0, 10.0, 90.0, 70.0]


def circular_features(degrees):
    radians = np.deg2rad(degrees)
    return np.column_stack([np.sin(radians), np.cos(radians)])


def build_feature_vector(signatures, individual, angles):
    rows = signatures[
        (signatures["jeu"] == "train")
        & (signatures["individu"] == individual)
        & (signatures["angle_illumination"].isin(angles))
    ]

    features = []
    for angle in angles:
        row = rows[rows["angle_illumination"] == angle]
        if row.empty:
            features.extend([np.nan, np.nan, np.nan, np.nan])
            continue

        row = row.iloc[0]
        luminosity = float(row["luminosite_lineaire"])
        saturation = float(row["saturation_moyenne"])
        hue_sin, hue_cos = circular_features(np.array([row["teinte_degres"]]))[0]
        features.extend([luminosity, saturation, hue_sin, hue_cos])

    vector = np.array(features, dtype=np.float64)
    if np.isnan(vector).any():
        return None
    return vector


def evaluate_subset(signatures, angles):
    individuals = sorted(signatures[signatures["jeu"] == "train"]["individu"].unique())
    predictions = []

    for validation_individual in individuals:
        train_individuals = [x for x in individuals if x != validation_individual]

        train_vectors = []
        train_classes = []

        for individual in train_individuals:
            vector = build_feature_vector(signatures, individual, angles)
            if vector is None:
                continue

            row = signatures[
                (signatures["jeu"] == "train")
                & (signatures["individu"] == individual)
            ].iloc[0]

            train_vectors.append(vector)
            train_classes.append(row["classe"])

        validation_vector = build_feature_vector(signatures, validation_individual, angles)
        if validation_vector is None or len(set(train_classes)) < 2:
            continue

        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(np.vstack(train_vectors))
        validation_scaled = scaler.transform(validation_vector.reshape(1, -1))

        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(train_scaled, train_classes)

        predicted = model.predict(validation_scaled)[0]
        actual_row = signatures[
            (signatures["jeu"] == "train")
            & (signatures["individu"] == validation_individual)
        ].iloc[0]

        predictions.append({
            "subset_angles": ",".join(str(int(x)) for x in angles),
            "individu_cache": int(validation_individual),
            "classe_reelle": actual_row["classe"],
            "classe_predite": predicted,
            "correct": actual_row["classe"] == predicted,
        })

    result = pd.DataFrame(predictions)
    if result.empty:
        return result

    result["exactitude"] = result["correct"].mean()
    return result


def main():
    signatures = pd.read_csv(SIGNATURE_CSV)
    signatures = signatures[signatures["jeu"] == "train"]

    all_angles = sorted(signatures["angle_illumination"].unique())
    subsets = {
        "10_angles": all_angles,
        "top_3": TOP_THREE,
        "top_5": TOP_FIVE,
        "top_6": TOP_SIX,
        "top_7": TOP_SEVEN,
        "top_8": TOP_EIGHT,
        "top_9": TOP_NINE,
    }

    results = []
    for name, angles in subsets.items():
        result = evaluate_subset(signatures, angles)
        if not result.empty:
            results.append(result)

    if not results:
        raise ValueError("Aucune prédiction de validation n'a pu être calculée")

    final = pd.concat(results, ignore_index=True)
    final.to_csv(OUTPUT_CSV, index=False)

    print(final.to_string(index=False))
    print("\nRésultats :", OUTPUT_CSV)


if __name__ == "__main__":
    main()
