"""Chemins du projet : le SEUL endroit où l'emplacement des données est défini.

Par défaut, les données sont attendues dans ./DataChallenge_Nacre/ (données confidentielles, non incluses dans le dépôt).
Pour un autre emplacement : export NACRE_DATA_DIR=/chemin/vers/DataChallenge_Nacre
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = Path(os.environ.get("NACRE_DATA_DIR", ROOT / "DataChallenge_Nacre"))
TRAIN_DIR = DATA_DIR / "dataset_etudiants"
TEST_DIR = DATA_DIR / "dataset_jury"
TRAIN_CSV = TRAIN_DIR / "dataset_nacre_train.csv"
TEST_CSV = TEST_DIR / "dataset_nacre_test.csv"

# Sorties locales (cache/ et features/ : dérivées des données, non incluses dans le dépôt)
CACHE_DIR = ROOT / "cache"
FEATURES_DIR = ROOT / "features"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
PREDICTIONS_DIR = ROOT / "predictions"

SEED = 42
