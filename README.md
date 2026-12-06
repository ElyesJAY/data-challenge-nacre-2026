# Data Challenge Nacre 2026

Identifier l'origine biologique de la nacre (classe › ordre › genre) à partir d'imagerie non invasive :
**microstructure** (microscope ×200, ×500, ×1500) et **réflectance** (photos macro sous 10 angles d'éclairage).

## Ce que nous avons trouvé

| Question | Réponse |
|---|---|
| La microstructure permet-elle d'identifier la nacre ? | **Oui, jusqu'au genre**, sur des lots jamais vus : 27/28 coquillages bien classés à la classe, 15/20 à l'ordre, 12/13 au genre. |
| Et la réflectance (macro) ? | Avec 5 coquillages, elle **ne permet pas de classer** (niveau du hasard), mais elle **décrit l'irisation** et permet de comparer un objet aux coquillages connus. |
| Quel grossissement ? | Le **×200 seul** classe 28/28 coquillages au niveau de la classe. |
| Les 4 coquillages du jury ? | 3 identifiés (Haliotis ; Pinctada ×2). **lot20_ind6 : « Indéterminé »** : aucune méthode n'est conclusive, nous ne forçons pas de réponse. |
| L'espèce ? | Non annoncée : chaque espèce n'existe que dans un seul lot, elle ne peut pas être validée. |

Principe : **le micro identifie ; le macro décrit, compare et vérifie.**
Tous les scores sont mesurés en **cachant un lot entier** (une séance photo) à chaque tour : c'est la situation
réelle d'un objet nouveau, photographié un autre jour.

## MEG APP, l'application

```bash
streamlit run app/dashboard.py
```

Pour les restaurateurs et les chercheurs : déposer les photos microscope d'un objet et obtenir une identification
prudente, avec sa fiabilité.

| Page | Contenu |
|---|---|
| Accueil | Présentation de l'application et tutoriel en 4 étapes |
| Application | Dépôt des photos (TIFF, PNG, JPEG ; photos brutes du microscope recadrées automatiquement) ou exemple, puis analyse |
| Résultats | **Résultat** (réponse, fiabilité par niveau, références ressemblantes, fiche à télécharger), **Dashboard** (photos, netteté, position parmi les références), **Histogramme** (vote des photos), **Matrice de confusion** (fiabilité mesurée) |
| À propos | Comment ça marche, lire les résultats, bien photographier, lexique |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Les données sont confidentielles et ne sont pas incluses dans ce dépôt. Placer le dossier fourni par les
organisateurs à la racine :

```
DataChallenge_Nacre/
  dataset_etudiants/   (micro/, macro/, dataset_nacre_train.csv)
  dataset_jury/        (micro/, macro/, dataset_nacre_test.csv)
data/macro_original/macro/<lot20_indk>/   (TIFF macro d'origine)
```

Autre emplacement : variable d'environnement `NACRE_DATA_DIR`.

## Reproduire les résultats

```bash
python run_micro.py   # micro : préparation, DINOv2, modèle, prédictions, analyses, fusion (~15 min)
python run_macro.py   # macro : calibration, fusion des poses, descripteurs, comparaisons (~6 min)
```

`run_micro.py --liste` affiche les étapes ; `--depuis <étape>` reprend à une étape.
L'énergie de chaque étape est estimée par CodeCarbon (`results/energie.csv`).

## Organisation

```
config.py               chemins des données et des résultats
run_micro.py            chaîne micro complète
run_macro.py            chaîne macro complète
src/micro/              préparation des photos, DINOv2, validation par lot, modèle final, prédiction
src/macro/              calibration, fusion des poses, masques de nacre, descripteurs, comparaisons
src/common/             analyses de fiabilité micro, fusion macro + micro, mesure d'énergie
app/                    application MEG APP (Streamlit)
models/micro/           modèle micro final
predictions/            prédictions micro des coquillages du jury
results/                tableaux de résultats (CSV) et figures
```

## Principaux fichiers de résultats

| Fichier | Contenu |
|---|---|
| `results/verdict_jury.csv` | Verdict final des 4 coquillages du jury |
| `results/micro_scores.csv` | Scores micro par niveau et par grossissement, avec intervalle de confiance |
| `results/micro_permutation.csv` | Test de permutation : le score n'est pas dû au hasard (p = 0,005) |
| `results/micro_seuil.csv` | Réussite au-dessus et en dessous du seuil de confiance 0,65 |
| `results/fusion_macro_micro.csv` | Règles de fusion testées sur lot20_ind1-5, appliquées à ind6 |
| `results/fusion_sensibilite_ind6.csv` | ind6 par grossissement (information, ne change pas le verdict) |
| `results/macro_classification.csv` | Les 36 configurations macro testées (niveau du hasard) |
| `results/macro_prediction_ind6*.csv` | Ressemblance macro d'ind6 aux coquillages connus |
| `results/macro_temps_de_pose.csv`, `macro_angles_*.csv` | Base du protocole de prise de vue allégé |
| `results/energie.csv` | Énergie et CO₂ estimés de chaque étape |

## Règles suivies

- Validation **par lot caché** (13 lots) pour le micro, **un individu caché à chaque tour** pour le macro.
- Les coquillages du jury n'ont servi à régler **aucune** étape.
- Seuil de confiance 0,65 et règles de fusion fixés **avant** de voir les résultats.
- Sous le seuil, le modèle répond « Indéterminé » plutôt que de risquer une erreur.
