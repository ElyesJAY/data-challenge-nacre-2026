"""Analyse d'un objet nacré à partir de photos microscope : lecture, contrôle qualité, identification.

Le traitement est exactement celui de l'entraînement : recadrage des photos brutes du microscope,
réduction à 1024 px de large, correction de couleur « gray world », 8 carrés de 224 px vus par DINOv2,
puis le modèle micro par niveau taxonomique et le vote de toutes les photos.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from app.lib import data

Image.MAX_IMAGE_PIXELS = None
FORMAT_BRUT = (2048, 1536)            # taille des photos brutes du microscope du jeu de référence
RE_GROSS = re.compile(r"200x(200|500|1500)", re.IGNORECASE)
NIVEAUX = ["classe", "ordre", "genre", "espece"]


@dataclass
class Photo:
    nom: str
    image: Image.Image                 # image prête pour l'analyse (recadrée si brute, 1024 px de large)
    grossissement: str                 # x200, x500, x1500 ou « inconnu »
    nettete: float
    brute: bool                        # format brut du microscope de référence
    avertissements: list[str] = field(default_factory=list)


# ----------------------------------------------------------------- lecture
def lire_image(contenu: bytes) -> Image.Image:
    """Lit n'importe quel TIFF, PNG ou JPEG et renvoie une image RVB 8 bits.

    Gère les TIFF multipages (1re page), 16 bits, niveaux de gris, avec transparence ou en CMJN.
    """
    im = Image.open(io.BytesIO(contenu))
    try:
        im.seek(0)
    except EOFError:
        pass
    im = ImageOps.exif_transpose(im) if im.format == "JPEG" else im
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(im, dtype=np.float64)
        hi = np.percentile(a, 99.9) or a.max() or 1.0
        im = Image.fromarray(np.clip(a / hi * 255, 0, 255).astype(np.uint8))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        fond = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(fond, im)
    return im.convert("RGB")


def grossissement_du_nom(nom: str) -> str:
    m = RE_GROSS.search(nom)
    return f"x{m.group(1)}" if m else "inconnu"


def preparer(nom: str, contenu: bytes, gross_force: str | None = None) -> Photo:
    """Photo déposée -> Photo prête : recadrage (si format brut), 1024 px de large, netteté."""
    from src.micro.preprocess import OUT_WIDTH, Y0, Y1
    im = lire_image(contenu)
    brute = im.size == FORMAT_BRUT
    a = np.asarray(im)
    trop_petite = min(a.shape[:2]) < 448
    if brute:
        a = a[Y0:Y1]                                    # retire la date (haut) et l'échelle (bas)
    h = max(1, round(a.shape[0] * OUT_WIDTH / a.shape[1]))
    a = cv2.resize(a, (OUT_WIDTH, h), interpolation=cv2.INTER_AREA)
    nettete = float(cv2.Laplacian(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    g = gross_force or grossissement_du_nom(nom)
    avert = []
    if not brute:
        avert.append("format différent des photos de référence (2048×1536) : pas de recadrage automatique")
    if trop_petite:
        avert.append("image de faible résolution : la texture fine risque d'être perdue")
    return Photo(nom, Image.fromarray(a), g, nettete, brute, avert)


# ----------------------------------------------------------------- DINOv2 et modèle
@st.cache_resource(show_spinner="Chargement du modèle de vision DINOv2 (une seule fois)…")
def _dino(nom_modele: str):
    import torch
    from src.micro.dinov2_extractor import get_device
    device = get_device()
    model = torch.hub.load("facebookresearch/dinov2", nom_modele, verbose=False).eval().to(device)
    return model, device


def fiche_dinov2(im: Image.Image, nom_modele: str) -> np.ndarray:
    """Image prête -> 768 nombres (même calcul que pour les coquillages de référence)."""
    import torch
    from src.micro import features_colornorm_patches as fcp
    model, device = _dino(nom_modele)
    with torch.no_grad():
        out = model.forward_features(fcp.prepare(im).to(device))
        v = torch.cat([out["x_norm_clstoken"], out["x_norm_patchtokens"].mean(1)], dim=1)
    return v.mean(0).float().cpu().numpy()


@st.cache_data(show_spinner=False)
def references() -> dict | None:
    """Fiches moyennes des coquillages de référence (+ seuil « hors domaine »)."""
    import joblib
    p = data.config.MODELS_DIR / "micro" / "micro_references.joblib"
    if not p.exists():
        return None
    r = joblib.load(p)
    meta = r["meta"] if isinstance(r["meta"], pd.DataFrame) else pd.DataFrame(r["meta"])
    F = np.asarray(r["fiches"], dtype=np.float64)
    Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
    S = Fn @ Fn.T
    np.fill_diagonal(S, -1)
    voisin = S.max(1)                                   # ressemblance de chaque référence à sa plus proche
    return {"meta": meta.reset_index(drop=True), "fiches": Fn, "seuil_domaine": float(voisin.min()),
            "voisin_typique": float(np.median(voisin))}


def analyser(photos: list[Photo], progression=None) -> dict:
    """Identification d'UN objet à partir de toutes ses photos (vote)."""
    from src.micro.predict import identifier, probas_par_niveau
    bundle = data.micro_bundle()
    X = []
    for k, ph in enumerate(photos):
        X.append(fiche_dinov2(ph.image, bundle["dinov2"]))
        if progression:
            progression(k + 1, len(photos))
    X = np.stack(X)
    probas = probas_par_niveau(bundle, X)
    moy = {lv: p.mean() for lv, p in probas.items()}
    res = identifier(bundle, moy)

    refs = references()
    voisins, domaine = None, None
    if refs is not None:
        f = X.mean(0)
        sim = refs["fiches"] @ (f / np.linalg.norm(f))
        top = np.argsort(-sim)[:5]
        voisins = refs["meta"].iloc[top].assign(ressemblance=sim[top])
        domaine = {"ressemblance_max": float(sim.max()), "seuil": refs["seuil_domaine"],
                   "typique": refs["voisin_typique"], "hors_domaine": bool(sim.max() < refs["seuil_domaine"])}

    if domaine and domaine["hors_domaine"]:
        etat = "Hors domaine"
    elif res[0]["statut"] == "ok":
        etat = "Identifié"
    else:
        etat = "Indéterminé"

    par_photo = pd.DataFrame({"photo": [p.nom for p in photos], "grossissement": [p.grossissement for p in photos],
                              "nettete": [p.nettete for p in photos]})
    for lv, p in probas.items():
        for c in p.columns:
            par_photo[f"{lv}:{c}"] = p[c].values
    return {"etat": etat, "niveaux": res, "probas": probas, "moyennes": moy, "par_photo": par_photo,
            "voisins": voisins, "domaine": domaine, "seuil": bundle["seuil_confiance"],
            "n_photos": len(photos), "fiche": X.mean(0)}


def phrase(res: dict) -> str:
    """Réponse en une phrase, compréhensible par tous."""
    sure = [r for r in res["niveaux"] if r["statut"] == "ok" and r["niveau"] != "espece"]
    if res["etat"] == "Hors domaine":
        return ("Ces photos ne ressemblent à aucun coquillage de la collection de référence : "
                "le modèle ne peut pas répondre de façon fiable.")
    if not sure:
        return "Le modèle hésite dès la classe : il préfère ne pas répondre plutôt que de risquer une erreur."
    chemin = " › ".join(r["prediction"] for r in sure)
    stop = next((r for r in res["niveaux"] if r["statut"] in ("incertain", "non couvert") and r["niveau"] != "espece"), None)
    s = f"Nacre identifiée : **{chemin}**."
    if stop:
        s += f" Au niveau {stop['niveau']}, le modèle {'hésite' if stop['statut'] == 'incertain' else 'ne connaît pas cette branche'}."
    return s
