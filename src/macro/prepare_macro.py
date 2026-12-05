"""Prépare les images macroscopiques originales pour l'analyse et l'entraînement.

Par défaut, le script :
- applique un recadrage fixe (900, 100, 7388, 5280) sur les images 8288 x 5520 ;
- redimensionne chaque image recadrée en 512 x 512 ;
- conserve les paramètres du CSV associés à chaque image ;
- produit uniquement les fichiers préparés demandés.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image


DEFAULT_CROP = (900, 100, 7388, 5280)
INVALID_MACRO_FILES = {
    "Session_studio-205.tif",
    "Session_studio-206.tif",
    "Session_studio-207.tif",
    "Session_studio-208.tif",
    "Session_studio-209.tif",
}


def parse_args() -> argparse.Namespace:
    project = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(description="Préparation des images macro")
    parser.add_argument("--train-csv", type=Path, default=Path(r"C:\Users\cherg\Downloads\dataia\extracted\dataset_etudiants\dataset_nacre_train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path(r"C:\Users\cherg\Downloads\dataia\extracted\dataset_jury\dataset_nacre_test.csv"))
    parser.add_argument("--original-dir", type=Path, default=project / "data" / "macro_original" / "macro")
    parser.add_argument("--output-dir", type=Path, default=project / "data" / "macro_prepared")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--crop", type=int, nargs=4, default=DEFAULT_CROP, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--preview", action="store_true", help="Crée aussi une grille PNG de toutes les images préparées")
    parser.add_argument("--preview-only", action="store_true", help="Ne prépare pas les images, crée seulement la grille des originaux")
    return parser.parse_args()


def load_metadata(train_csv: Path, test_csv: Path) -> pd.DataFrame:
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)
    train["jeu"] = "train"
    test["jeu"] = "test"
    metadata = pd.concat([train, test], ignore_index=True)
    return metadata[metadata["dossier"] == "macro"].copy()


def prepare_image(source: Path, destination: Path, crop: tuple[int, int, int, int], size: int) -> tuple[int, int]:
    original_size = None

    try:
        with Image.open(source) as image:
            original_size = image.size
            image.load()
            if image.mode != "RGB":
                image = image.convert("RGB")

            cropped = image.crop(crop)
            prepared = cropped.resize((size, size), Image.Resampling.LANCZOS)
    except Exception:
        import cv2

        image_array = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        if image_array is None:
            raise ValueError(f"TIFF invalide ou illisible : {source}")

        if image_array.ndim == 2:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
        elif image_array.shape[2] == 4:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_BGRA2RGB)
        else:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)

        original_size = (image_array.shape[1], image_array.shape[0])
        cropped_array = image_array[crop[1]:crop[3], crop[0]:crop[2]]
        if cropped_array.size == 0:
            raise ValueError(f"Recadrage hors image : {source}")

        cropped_array = cv2.resize(cropped_array, (size, size), interpolation=cv2.INTER_LANCZOS4)
        prepared = Image.fromarray(cropped_array)

    destination.parent.mkdir(parents=True, exist_ok=True)
    prepared.save(destination, format="JPEG", quality=95, subsampling=0)

    return original_size


def create_preview(prepared_dir: Path, output_file: Path, metadata: pd.DataFrame) -> None:
    from PIL import ImageDraw

    tile_width = 320
    tile_height = 240
    sheet = Image.new("RGB", (tile_width * 10, tile_height * 6), "white")
    draw = ImageDraw.Draw(sheet)

    for individu in range(1, 7):
        for angle in range(0, 100, 10):
            rows = metadata[(metadata["individu"] == individu) & (metadata["angle_illumination"] == angle)]
            if rows.empty:
                continue

            row = rows.iloc[0]
            source_name = Path(str(row["nom_image"])).stem
            image_path = prepared_dir / f"ind{individu}" / f"{source_name}.jpg"
            if not image_path.exists():
                continue

            with Image.open(image_path) as image:
                image.thumbnail((tile_width - 16, tile_height - 38))
                column = angle // 10
                row_index = individu - 1
                x = column * tile_width + (tile_width - image.width) // 2
                y = row_index * tile_height + (tile_height - image.height - 28) // 2
                sheet.paste(image.convert("RGB"), (x, y))

            draw.text((column * tile_width + 8, row_index * tile_height + 8), f"ind{individu} | {angle}°", fill="black")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_file, "PNG")


def main() -> None:
    args = parse_args()
    crop = tuple(args.crop)

    metadata = load_metadata(args.train_csv, args.test_csv)
    rows = []

    for _, row in metadata.iterrows():
        individu = int(row["individu"])
        source = args.original_dir / f"lot20_ind{individu}" / str(row["nom_image"])
        if not source.exists():
            continue

        destination = args.output_dir / f"ind{individu}" / f"{source.stem}.jpg"

        if source.name in INVALID_MACRO_FILES:
            print(f"IMAGE EXCLUE — fichier invalide connu : {source.name}")
            continue

        if not args.preview_only:
            try:
                original_size = prepare_image(source, destination, crop, args.size)
            except (OSError, ValueError) as error:
                print(f"IMAGE IGNORÉE : {source.name} — {error}")
                continue
        else:
            with Image.open(source) as image:
                original_size = image.size

        result = row.to_dict()
        result["source_path"] = str(source)
        result["prepared_path"] = str(destination)
        result["original_width"] = original_size[0]
        result["original_height"] = original_size[1]
        result["crop_left"] = crop[0]
        result["crop_top"] = crop[1]
        result["crop_right"] = crop[2]
        result["crop_bottom"] = crop[3]
        result["prepared_size"] = args.size
        rows.append(result)

    journal = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    journal.to_csv(args.output_dir / "prepare_macro.csv", index=False)

    if args.preview:
        create_preview(args.output_dir, args.output_dir / "grille_macro_preparee.png", metadata)

    print(f"Images préparées : {len(journal)}")
    print(f"Dossier : {args.output_dir}")
    print(f"Journal : {args.output_dir / 'prepare_macro.csv'}")
    if args.preview:
        print(f"Grille : {args.output_dir / 'grille_macro_preparee.png'}")


if __name__ == "__main__":
    main()
