"""Relance tout le pipeline MACRO dans l'ordre (ou à partir d'une étape).

    python run_macro.py                    # tout (~1 h : cache ~10 min, calibration ~6 min, angles ~15 min)
    python run_macro.py --depuis classify  # seulement classification -> robustesse -> angles -> prédiction
    python run_macro.py --liste            # affiche les étapes

Règle : ind6 (jury) n'est utilisé pour AJUSTER aucune étape (courbe de réponse, balance des blancs
de référence, seuils, normalisations, ACP, sélection, modèles) ; il est seulement transformé / projeté.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ETAPES = ["cache", "masks", "explore", "calibrate", "fuse", "features", "features_dinov2",
          "analyse_features", "classify", "predict", "robustesse", "angles"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depuis", choices=ETAPES, default=ETAPES[0])
    ap.add_argument("--liste", action="store_true")
    args = ap.parse_args()
    if args.liste:
        print("\n".join(f"{k + 1:2d}. src.macro.{e}_macro" for k, e in enumerate(ETAPES)))
        return
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1")}
    for etape in ETAPES[ETAPES.index(args.depuis):]:
        print(f"\n########## {etape} ##########", flush=True)
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", f"src.macro.{etape}_macro"], env=env)
        if r.returncode:
            sys.exit(f"Échec à l'étape {etape} (code {r.returncode})")


if __name__ == "__main__":
    main()
