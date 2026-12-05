"""Étape 0 du pipeline macro : cache réduit des TIFF originaux + statistiques pleine résolution.

Pourquoi ce script (remplace l'ancien prepare_macro.py, supprimé — historique git, commit 1b98efd) :
- conserve le rapport d'aspect (8288x5520 -> 1036x690, facteur 8, moyenne par blocs) ;
- stocke en PNG 8 bits sans perte (pas de recompression JPEG) ;
- mesure sur l'image PLEINE résolution la part de pixels écrêtés / bouchés par canal ;
- relit l'EXIF (t, N, ISO) et les multiplicateurs de balance des blancs darktable (XMP),
  pour pouvoir vérifier / corriger la radiométrie plus tard ;
- détecte automatiquement les fichiers illisibles (pas de liste en dur).

Exécution (depuis la racine du projet) :
    python -m src.macro.cache_macro            # ~10 min, parallèle
"""
from __future__ import annotations

import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

MACRO_DIR = ROOT / "data" / "macro_original" / "macro"
OUT_DIR = config.CACHE_DIR / "macro"
FACTOR = 8
HIGH, LOW = 250, 5  # seuils 8 bits pour "écrêté" / "bouché"

Image.MAX_IMAGE_PIXELS = None


def load_metadata() -> pd.DataFrame:
    train = pd.read_csv(config.TRAIN_CSV).assign(jeu="train")
    test = pd.read_csv(config.TEST_CSV).assign(jeu="test")
    df = pd.concat([train, test], ignore_index=True)
    df = df[df["dossier"] == "macro"].copy()
    df["t"] = df["vitesse_obturation_(s)"].map(lambda v: float(Fraction(str(v).strip())))
    return df.reset_index(drop=True)


def white_balance(xmp: str) -> tuple[float, float, float]:
    for li in re.findall(r"<rdf:li\b(.*?)/>", xmp, re.S):
        if 'operation="temperature"' in li:
            raw = bytes.fromhex(re.search(r'params="([0-9a-f]+)"', li).group(1))
            r, g, b, _ = struct.unpack("<4f", raw[:16])
            return r, g, b
    return (np.nan, np.nan, np.nan)


def process(task: tuple[int, str, str]) -> dict:
    idx, source, dest = task
    out = {"idx": idx, "lisible": False}
    try:
        with Image.open(source) as im:
            xmp = im.tag_v2.get(700, b"")
            xmp = xmp.decode("utf8", "ignore") if isinstance(xmp, bytes) else str(xmp)
            exif = im.getexif().get_ifd(0x8769)
            im.load()
            arr = np.asarray(im.convert("RGB"))
    except Exception as error:  # fichier tronqué / corrompu
        out["erreur"] = str(error)[:120]
        return out

    h, w, _ = arr.shape
    out.update(
        lisible=True, largeur=w, hauteur=h,
        exif_t=float(exif.get(33434, np.nan)), exif_N=float(exif.get(33437, np.nan)),
        exif_iso=exif.get(34855),
    )
    out["wb_r"], out["wb_g"], out["wb_b"] = white_balance(xmp)
    for c, name in enumerate("rgb"):
        out[f"ecretes_{name}"] = float((arr[..., c] >= HIGH).mean())
    out["ecretes_un_canal"] = float((arr >= HIGH).any(axis=2).mean())
    out["bouches_tous_canaux"] = float((arr <= LOW).all(axis=2).mean())

    # Moyenne par blocs FACTOR x FACTOR (anti-aliasing correct, rapide).
    hh, ww = h // FACTOR * FACTOR, w // FACTOR * FACTOR
    small = arr[:hh, :ww].reshape(hh // FACTOR, FACTOR, ww // FACTOR, FACTOR, 3).mean(axis=(1, 3))
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(small).astype(np.uint8)).save(dest, format="PNG")
    return out


def fix_orientation(df: pd.DataFrame) -> pd.DataFrame:
    """Certaines images sont en portrait (capteur d'orientation de l'appareil + module flip de darktable).

    La caméra est fixe : on remet ces images en paysage en choisissant la rotation (+90° ou -90°)
    qui ressemble le plus à la médiane des images paysage du même individu (corrélation en log).
    Idempotent : une image déjà paysage n'est pas touchée.
    """
    df["rotation_corrigee"] = 0
    for ind, group in df[df["lisible"]].groupby("individu"):
        portrait = group[group["largeur"] < group["hauteur"]]
        if portrait.empty:
            continue
        landscape = group[group["largeur"] >= group["hauteur"]]
        ref = np.median([np.log1p(np.asarray(Image.open(p).convert("L"), np.float32))
                         for p in landscape["cache_path"]], axis=0)
        ref = (ref - ref.mean()) / ref.std()
        for idx, row in portrait.iterrows():
            img = np.asarray(Image.open(row["cache_path"]))
            scores = {}
            for k in (1, 3):  # 90° anti-horaire / horaire
                cand = np.log1p(np.rot90(img, k).mean(axis=2))
                cand = (cand - cand.mean()) / cand.std()
                scores[k] = float((cand * ref).mean())
            k = max(scores, key=scores.get)
            Image.fromarray(np.ascontiguousarray(np.rot90(img, k))).save(row["cache_path"])
            df.loc[idx, "rotation_corrigee"] = 90 * k
            print(f"ind{ind} {row['nom_image']} : rotation {90 * k}° (corrélations {scores})")
    return df


def main() -> None:
    df = load_metadata()
    df["source_path"] = [str(MACRO_DIR / s / n) for s, n in zip(df["sous_dossier"], df["nom_image"])]
    df["cache_path"] = [str(OUT_DIR / s / (Path(n).stem + ".png")) for s, n in zip(df["sous_dossier"], df["nom_image"])]

    tasks = [(i, s, d) for i, (s, d) in enumerate(zip(df["source_path"], df["cache_path"]))]
    results = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for k, res in enumerate(pool.map(process, tasks, chunksize=2), 1):
            results.append(res)
            if k % 50 == 0:
                print(f"{k}/{len(tasks)}", flush=True)

    stats = pd.DataFrame(results).set_index("idx").sort_index()
    df = df.join(stats)
    df = fix_orientation(df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "index_macro.csv", index=False)

    bad = df[~df["lisible"]]
    print(f"Images en cache : {int(df['lisible'].sum())} / {len(df)}")
    print("Illisibles :", bad[["individu", "nom_image", "angle_illumination"]].to_dict("records"))
    print("Index :", OUT_DIR / "index_macro.csv")


if __name__ == "__main__":
    main()
