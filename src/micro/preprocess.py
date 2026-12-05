"""Étape 2 — Préparation des images micro.

Pour chaque image micro (train + jury) :
  1. recadrage de la bande centrale (lignes 80 à 1200) pour supprimer
     la date (en haut), l'objectif et l'échelle (en bas) ;
  2. réduction à 1024 px de large ;
  3. sauvegarde en PNG dans cache/micro/<split>/<individu>/ ;
  4. calcul d'un score de netteté (variance du laplacien) et de la couleur moyenne.

Produit aussi l'index cache/micro/index_micro.csv (une ligne par image).
⚠️ cache/ est ignoré par Git : il contient des données dérivées du dataset.

Lancement (depuis la racine du projet) :
    python -m src.micro.preprocess
"""
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import config

Y0, Y1 = 80, 1200          # bande gardée : sans date, objectif ni échelle
OUT_WIDTH = 1024           # largeur des images en cache
CACHE = config.CACHE_DIR / "micro"
TAXO = ["classe", "ordre", "famille", "genre", "espece"]
ZONE_RE = re.compile(r"_(\d+)_200x(\d+)\.tif$", re.IGNORECASE)


def load_index() -> pd.DataFrame:
    frames = []
    for split, csv_path, base in [("train", config.TRAIN_CSV, config.TRAIN_DIR),
                                  ("test", config.TEST_CSV, config.TEST_DIR)]:
        df = pd.read_csv(csv_path, dtype=str)
        df = df[df["dossier"] == "micro"].copy()
        df["split"] = split
        df["src_path"] = [str(base / d / s / n) for d, s, n in
                          zip(df["dossier"], df["sous_dossier"], df["nom_image"])]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    df["lot"] = df["lot"].astype(int)
    df["individu_id"] = [f"lot{l:02d}_ind{i}" for l, i in zip(df["lot"], df["individu"])]
    m = df["nom_image"].str.extract(ZONE_RE)
    df["zone"] = m[0].astype(int)
    df["grossissement"] = "x" + m[1]                       # x200, x500, x1500
    df["zone_id"] = df["individu_id"] + "_" + df["piece"] + "_z" + df["zone"].astype(str).str.zfill(2)
    for c in TAXO:                                         # « Inconnu » -> valeur manquante
        if c not in df:
            df[c] = np.nan
        df[c] = df[c].replace("Inconnu", np.nan)
    df["cache_path"] = [str(CACHE / s / ind / (Path(n).stem + ".png"))
                        for s, ind, n in zip(df["split"], df["individu_id"], df["nom_image"])]
    return df


def process_one(args):
    src, dst = args
    im = cv2.imread(src, cv2.IMREAD_COLOR)
    if im is None:
        return None
    crop = im[Y0:Y1]
    h = round(crop.shape[0] * OUT_WIDTH / crop.shape[1])
    small = cv2.resize(crop, (OUT_WIDTH, h), interpolation=cv2.INTER_AREA)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(dst, small)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    b, g, r = small.reshape(-1, 3).mean(0)
    return sharp, float(r), float(g), float(b)


def main():
    df = load_index()
    jobs = list(zip(df["src_path"], df["cache_path"]))
    with ProcessPoolExecutor() as ex:
        res = list(tqdm(ex.map(process_one, jobs, chunksize=4), total=len(jobs), desc="Préparation"))
    failed = [p for p, r in zip(df["src_path"], res) if r is None]
    if failed:
        print(f"⚠️ {len(failed)} images illisibles :", failed[:5])
    res = [r if r is not None else (np.nan,) * 4 for r in res]
    df[["nettete", "moy_R", "moy_G", "moy_B"]] = pd.DataFrame(res, index=df.index)

    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "index_micro.csv"
    df.drop(columns=["src_path"]).to_csv(out, index=False)

    print(f"\n✅ {len(df) - len(failed)} images préparées → {CACHE}")
    print(f"✅ Index → {out}")
    print("\nImages par split et grossissement :")
    print(df.groupby(["split", "grossissement"]).size().unstack())
    print(f"\nCoquillages : train={df[df.split == 'train'].individu_id.nunique()}, "
          f"test={df[df.split == 'test'].individu_id.nunique()}")
    print("\nNetteté par grossissement (médiane) :")
    print(df.groupby("grossissement")["nettete"].median().round(1))


if __name__ == "__main__":
    main()
