"""Mesure énergétique d'une étape du pipeline avec CodeCarbon (critère environnemental).

    with mesurer("micro", "features_colornorm_patches"):
        ...

Ajoute une ligne à results/energie.csv : partie, étape, durée (s), énergie (kWh), CO2e (kg),
méthode de mesure. Sur Mac, sans droits administrateur, CodeCarbon ESTIME la puissance à partir du
modèle de processeur : les valeurs sont des ordres de grandeur, pas une mesure au wattmètre.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

import config

OUT = config.RESULTS_DIR / "energie.csv"


@contextmanager
def mesurer(partie: str, etape: str):
    t0 = time.time()
    tracker = None
    try:
        from codecarbon import OfflineEmissionsTracker
        logging.getLogger("codecarbon").setLevel(logging.ERROR)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tracker = OfflineEmissionsTracker(country_iso_code="FRA", save_to_file=False,
                                              log_level="error", project_name=f"{partie}:{etape}")
        tracker.start()
    except Exception as e:  # CodeCarbon absent ou non supporté : on garde au moins la durée
        print(f"(CodeCarbon indisponible : {e})")
    try:
        yield
    finally:
        duree = time.time() - t0
        kwh = co2 = None
        if tracker is not None:
            try:
                co2 = tracker.stop()
                kwh = float(tracker.final_emissions_data.energy_consumed)
            except Exception:
                pass
        ligne = {"date": datetime.now().isoformat(timespec="seconds"), "partie": partie, "etape": etape,
                 "duree_s": round(duree, 1), "energie_kwh": kwh, "co2e_kg": co2,
                 "methode": "CodeCarbon (estimation, mix électrique France)" if tracker else "durée seule"}
        OUT.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([ligne]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"⚡ {partie}:{etape} — {duree:.0f} s, {kwh if kwh is not None else '?'} kWh")
