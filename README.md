# Data Challenge Nacre 2026

Identifier l'origine biologique de la nacre à partir d'imagerie non invasive.
Data Challenge IA Pau 2026, sujet porté par le laboratoire ETIS et l'Institut National du Patrimoine.

---

## 1. Installation et lancement

**1. Environnement Python**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Données** (confidentielles, non incluses dans ce dépôt) : les placer à la racine du projet ainsi :

```
DataChallenge_Nacre/
├── dataset_etudiants/     micro/, macro/, dataset_nacre_train.csv
└── dataset_jury/          micro/, macro/, dataset_nacre_test.csv
data/macro_original/macro/<lot20_indk>/      TIFF macro d'origine (pipeline macro)
```

Autre emplacement : variable d'environnement `NACRE_DATA_DIR`.

**3. Lancement**

```bash
python run_micro.py              # préparation, DINOv2, évaluation, modèle final, prédictions, analyses
python run_macro.py              # cache, masques, calibration, fusion HDR, descripteurs, comparaisons
streamlit run app/dashboard.py   # application MEG APP
```

`run_micro.py --liste` et `run_macro.py --liste` affichent les étapes ; `--depuis <étape>` reprend à une étape.
Le modèle DINOv2 est téléchargé automatiquement par `torch.hub` au premier lancement.
Les sorties intermédiaires (`cache/`, `features/`) sont régénérées par les chaînes et ne sont pas versionnées.

---

## 2. Le sujet

La nacre tapisse l'intérieur de la coquille de certains mollusques. Elle est faite de tablettes microscopiques
de carbonate de calcium, dont l'organisation diffère entre gastéropodes et bivalves et produit l'irisation.
On la retrouve dans de nombreux objets du patrimoine, où son origine biologique est aujourd'hui estimée à l'œil,
de façon souvent incertaine.

**Question centrale : est-il possible d'identifier la nacre à partir d'imagerie non invasive ?**

Questions guides du sujet :

1. Quelle technique d'acquisition (microstructure ou réflectance) est la plus pertinente ? Sont-elles complémentaires ?
2. Pour la microstructure, quels grossissements, ou quelle combinaison, classent le mieux ?
3. Pour la réflectance, comment sélectionner les images les plus pertinentes ?
4. Jusqu'à quel niveau taxonomique peut-on différencier les individus ? Certaines catégories sont-elles plus difficiles ?
5. Repère-t-on des incohérences dans la classification ?
6. Comment construire des modèles pertinents avec peu de données ? Une approche non supervisée est-elle adaptée ?

À terme, le projet vise un protocole d'identification non invasif et un outil d'aide à la classification
adaptés aux ateliers de restauration.

## 3. Les données

> Les données sont confidentielles et **ne sont pas incluses dans ce dépôt** (voir `.gitignore`).

Deux types d'images, décrits par un tableau CSV (une ligne par image) :

| | Micro : microstructure | Macro : réflectance |
|---|---|---|
| Contenu | Photos au microscope de la surface de la nacre | Photos d'un fragment sous un éclairage qui tourne |
| Prise de vue | 3 grossissements par zone : ×200, ×500, ×1500 | 10 angles d'éclairage (0° à 90°), plusieurs temps de pose par angle |
| Couverture | 32 coquillages répartis dans 13 lots (dont 4 pour le jury) | 6 coquillages, tous du lot 20 (dont 1 pour le jury) |
| Format | TIFF 2048×1536 | TIFF 8288×5520 |

Organisation des images :

```mermaid
flowchart TD
    L["Lot<br/>une séance de prise de vue"] --> I["Individu<br/>un coquillage"]
    I --> P["Pièce<br/>un fragment prélevé, a à f"]
    P --> Z["Zone<br/>un endroit de la pièce"]
    Z --> G1["Photo ×200"]
    Z --> G2["Photo ×500"]
    Z --> G3["Photo ×1500"]
    I -. "macro, lot 20 seulement" .-> A["10 angles d'éclairage<br/>× plusieurs temps de pose"]
```

Ce qu'il faut prédire, du plus général au plus précis :

```mermaid
flowchart LR
    C["Classe<br/>Bivalve, Gastéropode"] --> O["Ordre"] --> F["Famille"] --> G["Genre"] --> E["Espèce<br/>souvent « Inconnu »"]
```

Chaque ligne du CSV donne la **taxonomie** (classe › ordre › famille › genre › espèce, « Inconnu » quand un niveau
n'est pas sûr), l'**identité** (lot, individu, pièce), le **chemin** de l'image et les **conditions de prise de vue**
(grossissement ; angle, temps de pose et ouverture pour le macro).

L'emplacement attendu des données est donné en section 1.

## 4. Architecture

### Vue d'ensemble

```mermaid
flowchart LR
    D[(Données<br/>confidentielles)] --> M1[src/micro<br/>pipeline micro]
    D --> M2[src/macro<br/>pipeline macro]
    M1 --> MOD[models/micro<br/>modèle final]
    M1 --> R[(results/<br/>tableaux CSV)]
    M2 --> R
    M1 --> C[src/common<br/>fiabilité, fusion,<br/>énergie]
    M2 --> C
    C --> R
    MOD --> APP[app/<br/>MEG APP]
    R --> APP
```

Trois chaînes indépendantes, un point d'entrée par chaîne :

| Commande | Rôle |
|---|---|
| `python run_micro.py` | chaîne micro complète, avec mesure énergétique de chaque étape |
| `python run_macro.py` | chaîne macro complète |
| `streamlit run app/dashboard.py` | application MEG APP |

### Arborescence

```
config.py               chemins des données et des sorties : le SEUL endroit où ils sont définis
run_micro.py            orchestre la chaîne micro (une étape = un sous-processus mesuré)
run_macro.py            orchestre la chaîne macro
src/
├── micro/              microstructure
├── macro/              réflectance
└── common/             ce qui croise les deux : fiabilité, fusion, énergie
app/
├── dashboard.py        point d'entrée Streamlit (navigation)
├── lib/                analyse d'une photo, chargement des fichiers, charte, composants
├── views/              une page par fichier
└── assets/             logo et icône
models/micro/           modèle micro final (versionné, moins de 100 Ko)
predictions/            prédictions micro des coquillages du jury
results/                tableaux de résultats (CSV) et figures
cache/, features/       sorties intermédiaires locales (non versionnées)
```

### Chaîne micro (`src/micro/`)

```mermaid
flowchart LR
    subgraph PREP["1 · Préparer : preprocess.py"]
        A["Photo brute<br/>TIFF 2048×1536"] --> B["Recadrage<br/>date et échelle retirées"]
        B --> C["Réduction<br/>1024 px de large"]
    end
    subgraph DESC["2 · Décrire : features_colornorm_patches.py"]
        D["Couleur normalisée<br/>« gray world »"] --> E["8 carrés<br/>de 224 px"]
        E --> F["DINOv2 gelé<br/>768 nombres"]
    end
    subgraph DECI["3 · Décider : train_final.py, predict.py"]
        G["Régression logistique<br/>un modèle par niveau"] --> H["Vote des photos<br/>d'un coquillage"]
        H --> K["Descente prudente<br/>dans l'arbre"]
    end
    C --> D
    F --> G
```

Comment les fichiers s'enchaînent :

```mermaid
flowchart TD
    PRE[preprocess.py] --> CACHE[("cache/micro<br/>PNG + index")]
    CACHE --> FEAT["features_*.py<br/>une préparation par fichier"]
    EXT[dinov2_extractor.py] -.-> FEAT
    FEAT --> NPZ[("features/*.npz")]
    CLF[classifier.py] -.-> EVAL
    CLF -.-> TRAIN
    NPZ --> EVAL["evaluate.py<br/>validation par lot caché"]
    NPZ --> TRAIN["train_final.py<br/>modèle final"]
    NPZ --> UNS["unsupervised.py<br/>contrôle sans étiquettes"]
    TRAIN --> MODEL[("models/micro<br/>micro_model.joblib")]
    MODEL --> PRED["predict.py<br/>coquillages du jury"]
    MODEL --> APP["app/lib/analyse.py<br/>MEG APP"]
    EVAL --> RES[("results/")]
    UNS --> RES
```

| Étape | Fichier | Ce qu'il fait |
|---|---|---|
| 1. Préparation | `preprocess.py` | Index des images, recadrage de la bande centrale (retire la date et l'échelle incrustées), réduction à 1024 px, mesure de netteté, cache PNG |
| 2. Description | `dinov2_extractor.py` | Code commun d'extraction DINOv2 ViT-S/14 : vecteur = [jeton CLS ; moyenne des jetons de patch] |
| | `features_global.py`, `features_patches.py`, `features_gray.py`, `features_colornorm.py`, `features_colornorm_patches.py` | **Une préparation d'image par fichier** (image entière, carrés, gris, couleur normalisée, couleur normalisée + carrés), toutes comparées dans les mêmes conditions |
| 3. Classifieur | `classifier.py` | La recette du classifieur, à un seul endroit : `StandardScaler` + `LogisticRegression` équilibrée |
| 4. Évaluation | `evaluate.py` | Validation croisée par lot caché ou par individu caché, par niveau et par grossissement |
| 5. Modèle final | `train_final.py` | Entraîne un classifieur par niveau taxonomique et l'exporte en tableaux numpy |
| 6. Prédiction | `predict.py` | Vote des photos d'un coquillage, puis descente cohérente dans l'arbre avec seuil de confiance |
| Contrôle | `unsupervised.py` | Carte UMAP et regroupements KMeans sans étiquettes, voisins les plus proches |
| Figures | `figures.py` | Figures de synthèse |

### Chaîne macro (`src/macro/`)

```mermaid
flowchart LR
    T["TIFF macro<br/>10 angles × poses"] --> CA["cache_macro<br/>cache + EXIF"]
    CA --> MA["masks_macro<br/>masque de nacre"]
    MA --> CB["calibrate_macro<br/>courbe de réponse<br/>Debevec"]
    CB --> FU["fuse_macro<br/>fusion HDR<br/>radiance par angle"]
    FU --> FE["features_macro<br/>features_dinov2_macro<br/>descripteurs"]
    FE --> CL["classify_macro<br/>un individu caché"]
    FE --> PR["predict_macro<br/>ressemblance<br/>+ contrôle de domaine"]
    FE --> AN["angles_macro<br/>angles et poses utiles"]
    CL --> RO["robustesse_macro"]
    PR --> RO
```

| Étape | Fichier | Ce qu'il fait |
|---|---|---|
| 0 | `cache_macro.py` | Cache réduit des TIFF, lecture EXIF et balance des blancs, détection automatique des fichiers illisibles |
| 1 | `masks_macro.py` | Un masque de nacre par individu (caméra fixe) |
| | `explore_macro.py` | Exploration chiffrée et figures de contrôle |
| 2 | `calibrate_macro.py` | Calibration radiométrique (Debevec & Malik) : annule le post-traitement photo |
| 3 | `fuse_macro.py` | Fusion HDR des poses de chaque angle en une carte de radiance |
| 4 | `features_macro.py`, `features_dinov2_macro.py`, `tables_macro.py` | Descripteurs dans le masque : couleur, profil angulaire du reflet, texture, DINOv2 sur imagettes |
| | `analyse_features_macro.py` | Stabilité et redondance des descripteurs, sans étiquette |
| 5 | `classify_macro.py` | Classification Bivalve / Gastéropode, un individu caché, test de permutation exact |
| 6 | `predict_macro.py` | Ressemblance de l'individu du jury aux individus connus, contrôle de domaine |
| | `robustesse_macro.py`, `angles_macro.py` | Robustesse des conclusions ; choix des angles et des temps de pose |

### Partie commune (`src/common/`)

| Fichier | Rôle |
|---|---|
| `analyses_micro.py` | Fiabilité du micro : intervalles de confiance par lot, test de permutation, validation du seuil, voisins des coquillages du jury |
| `fusion_macro_micro.py` | Règles de combinaison micro + macro et verdict final |
| `energie.py` | Mesure de durée, d'énergie et de CO₂e de chaque étape (CodeCarbon) |

Combinaison micro + macro et verdict (`fusion_macro_micro.py`) :

```mermaid
flowchart LR
    MI["Micro<br/>P(Bivalve)"] --> R{"Règles fixes<br/>sans rien apprendre"}
    MA["Macro<br/>P(Bivalve)"] --> R
    R --> R1["Micro seul"]
    R --> R2["Moyenne"]
    R --> R3["Micro arbitré<br/>par le macro"]
    MI --> V{"Confiance micro<br/>≥ seuil dès la classe ?"}
    V -- oui --> ID["Identifié"]
    V -- non --> IN["Indéterminé"]
    MA -. "indice de ressemblance,<br/>jamais une décision" .-> IN
```

### Application (`app/`) : MEG APP

Outil pour restaurateurs et chercheurs : déposer les photos microscope d'un objet et obtenir une identification
prudente, avec sa fiabilité.

```mermaid
flowchart TD
    U["Le restaurateur dépose<br/>les photos d'un objet"] --> L["Lecture<br/>TIFF, PNG, JPEG"]
    L --> Q{"Format brut<br/>du microscope ?"}
    Q -- oui --> RC["Recadrage automatique"]
    Q -- non --> AV["Avertissement affiché"]
    RC --> T["Même traitement<br/>qu'à l'entraînement"]
    AV --> T
    T --> DOM{"Ressemble à un<br/>coquillage de référence ?"}
    DOM -- non --> HD["Hors domaine :<br/>pas de réponse"]
    DOM -- oui --> VOTE["Vote des photos<br/>+ descente prudente"]
    VOTE --> RES["Résultat : réponse, fiabilité par niveau,<br/>références ressemblantes, fiche téléchargeable"]
```

| Composant | Rôle |
|---|---|
| `views/accueil.py`, `application.py`, `resultats.py` | Accueil et tutoriel, dépôt des photos, résultat détaillé |
| `views/comment.py`, `lire.py`, `protocole.py`, `lexique.py` | Fonctionnement, lecture des résultats, consignes de prise de vue, lexique |
| `lib/analyse.py` | Lecture de tout TIFF / PNG / JPEG, **même traitement qu'à l'entraînement**, contrôle de qualité, contrôle « hors domaine », vote |
| `lib/data.py` | Chargement mis en cache des fichiers ; une page indique ce qui manque au lieu de planter |
| `lib/theme.py`, `lib/ui.py` | Charte graphique et composants communs |

## 5. Choix techniques

**Valider sur des séances jamais vues.** Les photos d'un même lot partagent la date incrustée, une teinte et un
niveau de netteté : un modèle peut apprendre la séance au lieu de la nacre. Toute l'évaluation micro se fait donc
en **cachant un lot entier** à chaque tour (`evaluate.py`), et l'évaluation macro en cachant un individu.
Une catégorie n'est évaluée que si elle compte au moins 3 coquillages dans au moins 2 lots.

```mermaid
flowchart TD
    S["13 lots d'entraînement"] --> K["Cacher un lot entier"]
    K --> A["Apprendre sur les 12 autres"]
    A --> P["Prédire les coquillages<br/>du lot caché"]
    P --> N{"Tous les lots<br/>ont été cachés ?"}
    N -- non --> K
    N -- oui --> SC["Score sur des séances<br/>jamais vues"]
```

**Neutraliser les indices de séance avant tout apprentissage.** Recadrage de la date et de l'échelle,
normalisation « gray world » de la couleur photo par photo.

**Un réseau pré-entraîné gelé plutôt qu'un réseau entraîné.** Avec quelques dizaines de coquillages,
réentraîner un réseau surapprendrait. DINOv2 ViT-S/14 (petite version) est utilisé tel quel comme extracteur ;
les caractéristiques sont calculées une fois et mises en cache.

**Découper en carrés.** DINOv2 travaille sur des images de 224 px : 8 carrés de 224 px par photo conservent les
détails fins de la microstructure qu'une réduction de l'image entière effacerait.

**Un modèle simple et interprétable.** Régression logistique standardisée, pondérée pour les classes rares,
un modèle par niveau taxonomique.

**Prédiction prudente et cohérente.** Les photos d'un coquillage votent (moyenne des probabilités). La descente
dans l'arbre reste dans la bonne branche (un genre doit appartenir à l'ordre prédit) et s'arrête sous un seuil de
confiance fixé à l'avance : le modèle répond « incertain » plutôt que de forcer une réponse.

```mermaid
flowchart TD
    V["Probabilités moyennes<br/>de toutes les photos"] --> C{"Classe :<br/>confiance ≥ seuil ?"}
    C -- non --> X1["Indéterminé"]
    C -- oui --> O{"Ordre de cette classe :<br/>confiance ≥ seuil ?"}
    O -- non --> X2["Classe seule"]
    O -- oui --> G{"Genre de cet ordre :<br/>confiance ≥ seuil ?"}
    G -- non --> X3["Classe › Ordre"]
    G -- oui --> X4["Classe › Ordre › Genre<br/>espèce : exploratoire"]
```

**Macro : physique de l'image avant apprentissage.** Les photos macro ayant été retouchées, la chaîne retrouve la
radiance réelle (calibration Debevec, fusion HDR) avant de calculer des descripteurs d'irisation.

**Fusion par règles fixes.** Seuls 6 coquillages ont à la fois du micro et du macro : la combinaison se fait par
des règles simples sans aucun poids appris, testées sur les individus connus.

**Les coquillages du jury ne règlent rien.** Aucun seuil, normalisation, choix de modèle ou de paramètre n'est
ajusté sur eux : ils sont seulement transformés et prédits.

**Modèle portable.** Le modèle final est exporté en simples tableaux numpy (moyennes, échelles, poids) et les
probabilités sont recalculées sans dépendre de la version de scikit-learn installée.

**Une approche par fichier, une recette à un seul endroit.** Chaque préparation d'image a son fichier, le
classifieur est défini une seule fois (`classifier.py`), les chemins une seule fois (`config.py`).

**Sobriété mesurée.** Chaque étape de la chaîne micro est mesurée par CodeCarbon (`results/energie.csv`) ;
la partie lourde (DINOv2) est calculée une fois et relue depuis le cache.

## 6. Confidentialité

Aucune image, aucun CSV du jeu de données et aucune caractéristique dérivée (`cache/`, `features/`, `*.npz`,
fiches de référence) n'est versionné. Le `.gitignore` les exclut explicitement.
