"""Relance le pipeline MICRO dans l'ordre, en mesurant le coût énergétique de chaque étape.

    python run_micro.py                     # tout (~15 min sur Mac M4 : l'extraction DINOv2 domine)
    python run_micro.py --depuis train_final
    python run_micro.py --liste

Chaque étape est mesurée par CodeCarbon (durée, énergie, CO2e estimés) ; le bilan est AJOUTÉ à
results/energie.csv (une ligne par étape et par exécution), lu par le dashboard.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from src.common.energie import mesurer

ETAPES = [
    ("preprocess", ["-m", "src.micro.preprocess"]),
    ("features_colornorm_patches", ["-m", "src.micro.features_colornorm_patches"]),
    ("train_final", ["-m", "src.micro.train_final"]),
    ("predict", ["-m", "src.micro.predict"]),
    ("evaluate", ["-m", "src.micro.evaluate", "--features", "vits14_colornorm_patches"]),
    ("analyses_micro", ["-m", "src.common.analyses_micro"]),
    ("unsupervised", ["-m", "src.micro.unsupervised"]),
    ("fusion", ["-m", "src.common.fusion_macro_micro"]),
]
NOMS = [e for e, _ in ETAPES]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depuis", choices=NOMS, default=NOMS[0])
    ap.add_argument("--liste", action="store_true")
    a = ap.parse_args()
    if a.liste:
        print("\n".join(f"{k + 1:2d}. {e}" for k, e in enumerate(NOMS)))
        return
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for nom, args in ETAPES[NOMS.index(a.depuis):]:
        print(f"\n########## micro : {nom} ##########", flush=True)
        with mesurer("micro", nom):
            r = subprocess.run([sys.executable, "-W", "ignore", *args], env=env)
        if r.returncode:
            sys.exit(f"Échec à l'étape {nom} (code {r.returncode})")


if __name__ == "__main__":
    main()
