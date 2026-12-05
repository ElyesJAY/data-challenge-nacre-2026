"""Code commun à toutes les approches d'extraction DINOv2 (micro).

Chaque approche (features_global.py, features_patches.py, ...) fournit seulement
une fonction `prepare(img) -> tenseur (N, 3, H, W)` qui dit comment présenter
l'image à DINOv2. Ce module s'occupe du reste :
  - chargement de DINOv2 gelé,
  - passage de chaque image du cache dans le modèle,
  - vecteur = [token CLS ; moyenne des patch tokens] (moyenné sur les N vues),
  - sauvegarde dans features/micro_<tag>.npz, aligné sur cache/micro/index_micro.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

import config

INDEX = config.CACHE_DIR / "micro" / "index_micro.csv"
MODELS = ["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14"]

# Normalisation attendue par DINOv2 (statistiques ImageNet)
to_tensor = T.Compose([T.ToTensor(),
                       T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def resize_global(img: Image.Image) -> Image.Image:
    """Image entière réduite à 518 x 280 (multiples de 14, ratio ~1.85 conservé)."""
    return img.resize((518, 280), Image.BICUBIC)


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_model_arg(description: str) -> str:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--model", default="dinov2_vits14", choices=MODELS)
    return ap.parse_args().model


@torch.no_grad()
def run(approach: str, prepare, model_name: str = "dinov2_vits14"):
    """Extrait les features de toutes les images micro avec la fonction `prepare`."""
    tag = f"{model_name.replace('dinov2_', '')}_{approach}"
    df = pd.read_csv(INDEX)
    device = get_device()
    print(f"Approche : {approach} | modèle : {model_name} | appareil : {device}")

    model = torch.hub.load("facebookresearch/dinov2", model_name, verbose=False).eval().to(device)

    t0 = time.time()
    feats = []
    for path in tqdm(df["cache_path"], desc=tag):
        img = Image.open(path).convert("RGB")
        x = prepare(img).to(device)
        out = model.forward_features(x)
        v = torch.cat([out["x_norm_clstoken"], out["x_norm_patchtokens"].mean(1)], dim=1)
        feats.append(v.mean(0).float().cpu().numpy())        # moyenne si plusieurs vues
    X = np.stack(feats)
    duration = time.time() - t0

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.FEATURES_DIR / f"micro_{tag}.npz"
    np.savez_compressed(out_path, X=X, cache_path=df["cache_path"].values)

    print(f"\n✅ Features {X.shape} → {out_path}")
    print(f"⏱️  {duration:.0f} s ({1000 * duration / len(df):.0f} ms/image)")
    return out_path
