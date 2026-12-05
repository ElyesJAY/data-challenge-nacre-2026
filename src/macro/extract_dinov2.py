"""Extrait les vecteurs DINOv2 gelés des images macro préparées."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from timm.data import resolve_model_data_config
from timm.data.transforms_factory import create_transform
from tqdm import tqdm


PROJECT = Path(__file__).resolve().parents[2]
PREPARED_CSV = PROJECT / "data" / "macro_prepared" / "prepare_macro.csv"
OUTPUT_DIR = PROJECT / "data" / "macro_dinov2"
OUTPUT_NPY = OUTPUT_DIR / "dinov2_vectors.npy"
OUTPUT_CSV = OUTPUT_DIR / "dinov2_metadata.csv"

MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
BATCH_SIZE = 4


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    model.eval()
    model.to(device)

    data_config = resolve_model_data_config(model)
    transform = create_transform(**data_config, is_training=False)

    print("Modèle :", MODEL_NAME)
    print("Appareil :", device)
    print("Transformations :", data_config)

    return model, transform, device


def main():
    metadata = pd.read_csv(PREPARED_CSV)
    metadata = metadata[metadata["jeu"].isin(["train", "test"])].copy()

    model, transform, device = load_model()
    vectors = []
    valid_metadata = []

    batch_images = []
    batch_rows = []

    def process_batch():
        if not batch_images:
            return

        batch = torch.stack(batch_images).to(device)
        with torch.inference_mode():
            batch_vectors = model(batch)

        vectors.extend(batch_vectors.detach().cpu().numpy().astype(np.float32))

        for row in batch_rows:
            valid_metadata.append(row.to_dict())

        batch_images.clear()
        batch_rows.clear()

    for _, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Extraction DINOv2"):
        image_path = Path(str(row["prepared_path"]))
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        tensor = transform(image)

        batch_images.append(tensor)
        batch_rows.append(row)

        if len(batch_images) >= BATCH_SIZE:
            process_batch()

    process_batch()

    if not vectors:
        raise RuntimeError("Aucun vecteur DINOv2 n'a été extrait")

    vector_array = np.vstack(vectors).astype(np.float32)
    metadata_output = pd.DataFrame(valid_metadata)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_NPY, vector_array)
    metadata_output.to_csv(OUTPUT_CSV, index=False)

    print("Vecteurs :", vector_array.shape)
    print("Matrice :", OUTPUT_NPY)
    print("Métadonnées :", OUTPUT_CSV)


if __name__ == "__main__":
    main()
