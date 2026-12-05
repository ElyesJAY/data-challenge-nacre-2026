"""Fusionne les vecteurs DINOv2 par individu et valide la classe avec LOIO."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


PROJECT = Path(__file__).resolve().parents[2]
VECTOR_DIR = PROJECT / "data" / "macro_dinov2"
VECTORS = VECTOR_DIR / "dinov2_vectors.npy"
METADATA = VECTOR_DIR / "dinov2_metadata.csv"
OUTPUT_CSV = PROJECT / "data" / "macro_dinov2_validation.csv"
INDIVIDUAL_CSV = PROJECT / "data" / "macro_dinov2_individus.csv"


def fusionne_individus(vectors, metadata):
    records = []
    individuals = []

    for (jeu, individu), indices in metadata.groupby(["jeu", "individu"]).groups.items():
        position = np.array(list(indices), dtype=np.int64)
        individual_vector = vectors[position].mean(axis=0)
        individual_vector = individual_vector / np.linalg.norm(individual_vector)

        row = metadata.loc[position[0]]
        individuals.append(individual_vector)

        records.append({
            "jeu": jeu,
            "individu": int(individu),
            "classe": row["classe"] if pd.notna(row["classe"]) else "Test",
            "nombre_vecteurs": len(position),
        })

    individual_matrix = np.vstack(individuals)
    individual_df = pd.DataFrame(records).sort_values(["jeu", "individu"])

    np.save(VECTOR_DIR / "dinov2_individus.npy", individual_matrix)
    individual_df.to_csv(INDIVIDUAL_CSV, index=False)

    print("Fiches individuelles :", individual_matrix.shape)
    print("Fichier fiches :", INDIVIDUAL_CSV)


def validate_individuals():
    vectors = np.load(VECTOR_DIR / "dinov2_individus.npy")
    individuals = pd.read_csv(INDIVIDUAL_CSV)
    train = individuals[individuals["jeu"] == "train"].copy()

    records = []

    for _, hidden in train.iterrows():
        hidden_individual = int(hidden["individu"])

        train_rows = train[train["individu"] != hidden_individual].copy()
        train_indices = train_rows.index.to_list()

        train_matrix = vectors[train_indices]
        train_classes = train_rows["classe"].tolist()

        hidden_position = train.index[train["individu"] == hidden_individual].tolist()[0]
        hidden_vector = vectors[hidden_position].reshape(1, -1)

        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_matrix)
        hidden_scaled = scaler.transform(hidden_vector)

        model = LogisticRegression(max_iter=2000, random_state=42)
        model.fit(train_scaled, train_classes)

        predicted = model.predict(hidden_scaled)[0]
        records.append({
            "individu_cache": hidden_individual,
            "classe_reelle": hidden["classe"],
            "classe_predite": predicted,
            "correct": hidden["classe"] == predicted,
        })

    result = pd.DataFrame(records)
    result["exactitude"] = result["correct"].mean()
    result.to_csv(OUTPUT_CSV, index=False)

    print("\nValidation Leave-One-Individual-Out :")
    print(result.to_string(index=False))
    print("\nRésultats :", OUTPUT_CSV)


def main():
    vectors = np.load(VECTORS)
    metadata = pd.read_csv(METADATA)

    if len(vectors) != len(metadata):
        raise ValueError("Nombre de vecteurs différent du nombre de lignes du journal")

    fusionne_individus(vectors, metadata)
    validate_individuals()


if __name__ == "__main__":
    main()
