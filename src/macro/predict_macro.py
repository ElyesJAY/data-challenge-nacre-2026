"""Prédiction finale Macro pour l'individu 6 avec les signatures couleur."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


PROJECT = Path(__file__).resolve().parents[2]
SIGNATURE_CSV = PROJECT / "data" / "macro_signatures.csv"
OUTPUT_CSV = PROJECT / "data" / "macro_prediction_individu6.csv"
ANGLES = [50.0, 40.0, 30.0, 0.0, 60.0]


def circular_features(degrees):
    radians = np.deg2rad(degrees)
    return np.column_stack([np.sin(radians), np.cos(radians)])


def feature_vector(df, individu):
    features = []
    rows = df[df["individu"] == individu]

    for angle in ANGLES:
        row = rows[rows["angle_illumination"] == angle]
        if row.empty:
            return None

        row = row.iloc[0]
        hue_sin, hue_cos = circular_features(
            np.array([row["teinte_degres"]])
        )[0]

        features.extend([
            float(row["luminosite_lineaire"]),
            float(row["saturation_moyenne"]),
            float(hue_sin),
            float(hue_cos),
        ])

    return np.array(features, dtype=np.float64)


def main():
    df = pd.read_csv(SIGNATURE_CSV)

    train_rows = df[df["jeu"] == "train"]
    test_rows = df[df["jeu"] == "test"]

    train_individuals = sorted(train_rows["individu"].unique())
    test_individuals = sorted(test_rows["individu"].unique())

    if test_individuals != [6]:
        raise ValueError(f"Test inattendu : individus {test_individuals}")

    X_train = []
    y_train = []

    for individu in train_individuals:
        vector = feature_vector(train_rows, individu)
        if vector is None:
            continue

        classe = train_rows[train_rows["individu"] == individu].iloc[0]["classe"]
        X_train.append(vector)
        y_train.append(classe)

    X_test = feature_vector(test_rows, 6)
    if X_test is None:
        raise ValueError("Le vecteur de l'individu 6 est incomplet")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(np.vstack(X_train))
    X_test_scaled = scaler.transform(X_test.reshape(1, -1))

    model = LogisticRegression(max_iter=2000, random_state=42)
    model.fit(X_train_scaled, y_train)

    prediction = model.predict(X_test_scaled)[0]
    probabilities = model.predict_proba(X_test_scaled)[0]

    result = pd.DataFrame([{
        "individu": 6,
        "prediction": prediction,
        **{
            f"proba_{classe}": float(probabilities[i])
            for i, classe in enumerate(model.classes_)
        },
        "angles_utilises": "50,40,30,0,60",
    }])

    result.to_csv(OUTPUT_CSV, index=False)

    print("Prédiction finale Macro :")
    print(result.to_string(index=False))
    print("Fichier :", OUTPUT_CSV)


if __name__ == "__main__":
    main()
