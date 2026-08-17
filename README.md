# 🛡️ Prédiction des Sinistres d'Assurance (Insurance Claims Prediction)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Projet académique complet de **Machine Learning** appliqué au secteur de l'assurance immobilière, développé et documenté dans le notebook [`Projet_final_final.ipynb`](Projet_final_final.ipynb).

L'objectif est de prédire la survenance d'un sinistre (`claim = 1` vs `claim = 0`) à partir des caractéristiques d'un bien immobilier assuré (surface, type de structure, fenêtres, localisation géographique, jardin, période de couverture, etc.).

---

## 📑 Sommaire
1. [Présentation du Dataset](#1-présentation-du-dataset)
2. [Architecture & Déroulement du Notebook](#2-architecture--déroulement-du-notebook)
3. [Question 1 : Analyse Exploratoire des Données (EDA)](#question-1--analyse-exploratoire-des-données-eda)
4. [Question 2 : Nettoyage & Prétraitement](#question-2--nettoyage--prétraitement)
5. [Question 3 : Feature Engineering & Encodage](#question-3--feature-engineering--encodage)
6. [Question 4 : Sélection des Descripteurs Discriminants](#question-4--sélection-des-descripteurs-discriminants)
7. [Question 5 : Modélisation, Évaluation & Optimisation](#question-5--modélisation-évaluation--optimisation)
8. [Installation & Exécution](#installation--exécution)
9. [Structure du Projet](#structure-du-projet)

---

## 1. 📊 Présentation du Dataset

Le fichier de données est [`insurance.xlsx`](insurance.xlsx), composé de deux feuilles :
- **Feuille `train`** : 5 014 lignes × 13 colonnes brutes.
- **Feuille `test`** : 2 147 lignes × 13 colonnes brutes.

### Dictionnaire initial des variables

| Variable | Type brut | Description |
|---|---|---|
| `policy_id` | Catégoriel (ID) | Identifiant unique du contrat d'assurance |
| `year` | Numérique (float) | Année de souscription / observation (2012 à 2016) |
| `coverage_period` | Numérique (float) | Durée de couverture du contrat (entre 0.5 et 1.0) |
| `is_residential` | Numérique (0/1) | Indicateur d'usage résidentiel (1 = Oui, 0 = Non) |
| `is_finished_and_fenced` | Catégoriel (texte) | État du bien (`V/N`, `N/V`, `V/V`, `N/N`) |
| `has_garden` | Catégoriel (texte) | Présence d'un jardin (`O` = Oui, `V` = Vrai/Non) |
| `locality` | Catégoriel (texte) | Zone d'habitation (`R` = Rural, `U` = Urbain) |
| `area_m2` | Numérique (float) | Surface au sol du bien en m² (de 1 à 20 840 m²) |
| `structure_type` | Catégoriel (texte) | Matériau du bâtiment (`Non-combustible`, `Fire-resistive`, `Ordinary`, `Wood-framed`) |
| `window_count` | Catégoriel (texte) | Nombre de fenêtres (`without`, `1`, `2`, ..., `9`, `>=10`) |
| `risk_score` | Numérique (NaN) | Score externe — **100% de valeurs manquantes** (5 014 NaN) |
| `Geo_Code` | Catégoriel (texte) | Code de zone géographique (1 116 zones distinctes dans le train) |
| `claim` | Catégoriel (cible) | Cible binaire : `non` (3 886 / 77.5%) vs `oui` (1 126 / 22.5%) |

---

## 2. 🔄 Architecture & Déroulement du Notebook

```mermaid
flowchart TD
    subgraph Q1["Question 1 : EDA"]
        A1["Chargement insurance.xlsx (train & test)"] --> A2["Inspection types & valeurs manquantes"]
        A2 --> A3["Visualisations des distributions & corrélation"]
    end

    subgraph Q2["Question 2 : Nettoyage"]
        B1["Suppression 2 lignes vides & policy_id / risk_score"] --> B2["Imputation médiane (area_m2) & mode (Geo_Code, has_garden)"]
        B2 --> B3["Nettoyage window_count ('without'->0, '>=10'->10)"]
        B3 --> B4["Clipping IQR (area_m2: max 4830) + QuantileTransformer"]
        B4 --> B5["Discrétisation KBinsDiscretizer(year, 5 bins)"]
        B5 --> B6["Variables spatiales : geo_claim_rate, geo_count, geo_risk_group"]
    end

    subgraph Q3["Question 3 : Encodage & Sélection"]
        C1["Encodage Geo_Code -> Geo_Code_num"] --> C2["Décomposition is_finished_and_fenced -> is_finished, is_fenced"]
        C2 --> C3["Encodage ordinal has_garden, locality, structure_type"]
        C3 --> C4["Analyse de colinéarité : suppression locality (-1.0) & is_fenced (1.0)"]
    end

    subgraph Q45["Questions 4 & 5 : Modélisation"]
        D1["Matrice X (10 features) & Split 70/30 stratifié + StandardScaler"] --> D2["Benchmark 9 modèles sur 10 features"]
        D2 --> D3["Importance RandomForest & sélection top 7 features (OOB Score)"]
        D3 --> D4["Sur-échantillonnage oversample_with_ratio (ratio=0.7 & 0.8)"]
        D4 --> D5["Benchmark 9 modèles sur 7 features"]
        D5 --> D6["Optimisation du seuil probabiliste (0.30 - 0.50)"]
        D6 --> D7["Validation Croisée Stratified K-Fold (k=4) & Leave-One-Out"]
        D7 --> D8["Entraînement final complet & Prédictions test_clean"]
    end

    Q1 --> Q2 --> Q3 --> Q45
```

---

## Question 1 : Analyse Exploratoire des Données (EDA)

Les cellules 0 à 13 effectuent une analyse exploratoire approfondie :
- **Dimensions initiales :** Train = $(5014, 13)$, Test = $(2147, 13)$.
- **Valeurs manquantes détectées :**
  - `risk_score` : 5 014 valeurs manquantes (100% NaN).
  - `area_m2` : 79 valeurs manquantes dans train.
  - `Geo_Code` : 75 valeurs manquantes dans train.
  - `has_garden` : 6 valeurs manquantes dans train.
  - 2 lignes entièrement vides en début de fichier Excel (indices 0 et 1).
- **Asymétrie de la surface (`area_m2`) :**
  - Minimum : 1 m², Médiane : 1 067 m², Moyenne : 1 876.9 m², Maximum : 20 840 m².
  - Présence d'outliers extrêmes nécessitant un traitement robuste.
- **Déséquilibre de classe sur `claim` :**
  - `non` : 3 886 (77.5%)
  - `oui` : 1 126 (22.5%)

---

## Question 2 : Nettoyage & Prétraitement

Les cellules 14 à 33 implémentent la chaîne de nettoyage :

1. **Suppression des lignes vides et identifiants :**
   - Suppression des lignes entièrement vides (`dropna(how="all")`) $\rightarrow$ taille $(5012, 13)$.
   - Suppression de `policy_id` (identifiant sans pouvoir prédictif).
   - Suppression de `risk_score` (100% NaN).
2. **Imputation des valeurs manquantes (fit sur Train uniquement pour éviter le Data Leakage) :**
   - `area_m2` : Imputation par la médiane du train ($1067.00\text{ m}^2$).
   - `Geo_Code` : Imputation par le mode du train (`6088`).
   - `has_garden` : Imputation par le mode du train (`O`).
3. **Nettoyage de `window_count` :**
   - Conversion de `"without"` en `0`, `">=10"` en `10`, et conversion en entiers.
4. **Traitement des outliers sur `area_m2` :**
   - Calcul des quartiles sur le train : $Q_1 = 530.00$, $Q_3 = 2250.00$, $IQR = 1720.00$.
   - Borne supérieure : $Q_3 + 1.5 \times IQR = 4830.00\text{ m}^2$. Clipping appliqué sur train et test.
   - Normalisation via `QuantileTransformer(output_distribution="normal", random_state=42)`.
5. **Discrétisation de `year` :**
   - Application de `KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")` pour regrouper les années de construction.
6. **Encodage de la variable cible `claim` :**
   - `non` $\rightarrow$ `0`, `oui` $\rightarrow$ `1`.
7. **Ingénierie de variables géographiques (`Geo_Code`) :**
   - Calcul de `geo_claim_rate` : taux historique moyen de sinistre par code postal.
   - Calcul de `geo_count` : nombre d'observations dans la zone.
   - Discrétisation en 5 classes de risque `geo_risk_group` (0 à 4) par quantiles, avec fallback sur la moyenne globale pour les zones inconnues du test.

---

## Question 3 : Feature Engineering & Encodage

Les cellules 34 à 44 transforment et sélectionnent les variables :

1. **`Geo_Code_num` :** Encodage via `LabelEncoder` (avec mapping et valeur $-1$ de secours pour le test).
2. **Décomposition de `is_finished_and_fenced` :**
   - `is_finished = 1` si `V/N` ou `V/V`, sinon `0`.
   - `is_fenced = 1` si `N/V` ou `V/V`, sinon `0`.
3. **Encodage Ordinal :**
   - `has_garden` : `[["O", "V"]]` $\rightarrow$ ordinal `[0, 1]`.
   - `locality` : `[["U", "R"]]` $\rightarrow$ ordinal `[0, 1]`.
   - `structure_type` : `[["Fire-resistive", "Non-combustible", "Ordinary", "Wood-framed"]]` $\rightarrow$ ordinal `[0, 1, 2, 3]`.
4. **Analyse de colinéarité & suppression :**
   - `locality` supprimée (corrélation $-1.0$ parfaite avec `has_garden`).
   - `is_fenced` supprimée (corrélation $+1.0$ parfaite avec `has_garden`).

---

## Question 4 : Sélection des Descripteurs Discriminants

Les cellules 45 à 52 traitent du choix des meilleures variables :

### 1. Liste complète des 10 features candidates
`['year', 'coverage_period', 'is_residential', 'has_garden', 'structure_type', 'area_m2', 'window_count', 'geo_count', 'geo_risk_group', 'is_finished']`

### 2. Importance des variables (RandomForest & Score OOB)

Entraînement d'un `RandomForestClassifier(n_estimators=300, min_samples_leaf=10, oob_score=True)` :

```text
Importance des variables (triées par ordre décroissant) :
-------------------------------------------------------
1. geo_risk_group     0.352128  ███████████████████████████████████
2. area_m2            0.294706  █████████████████████████████
3. geo_count          0.145007  ██████████████
4. window_count       0.068003  ███████
5. structure_type     0.046565  █████
6. year               0.041142  ████
7. coverage_period    0.019864  ██
8. is_residential     0.014409  █
9. has_garden         0.009407  █
10. is_finished       0.008768  █
```

> **Résultat de l'optimisation OOB :** Le nombre optimal de caractéristiques identifié par le pic d'OOB Score est **$k = 7$ features retenues** :
> `['geo_risk_group', 'area_m2', 'geo_count', 'window_count', 'structure_type', 'year', 'coverage_period']`

---

## Question 5 : Modélisation, Évaluation & Optimisation

### 5.1 Benchmark des 9 Modèles Candidats (sur les 7 features sélectionnées)

Évaluation sur le jeu de validation (Split Stratifié 70/30 : Train = 3 508, Val = 1 504) :

| Modèle | Accuracy | Precision | Recall | F1-Score | AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| 🥇 **LogisticRegression** | **0.8191** | **0.6422** | **0.4408** | **0.5228** | **0.8253** |
| 🥈 **MLP (Multi-Layer Perceptron)** | 0.8065 | 0.6124 | 0.3787 | 0.4680 | 0.8238 |
| 🥉 **Stacking (DT + RF + KNN $\rightarrow$ LR)** | 0.8085 | 0.6302 | 0.3580 | 0.4566 | 0.8196 |
| 4️⃣ **SVC (RBF Kernel)** | 0.8052 | 0.6119 | 0.3639 | 0.4564 | 0.8065 |
| 5️⃣ **GradientBoosting** | 0.8072 | 0.6277 | 0.3491 | 0.4487 | 0.8200 |
| 6️⃣ **RandomForest** | 0.8085 | 0.6404 | 0.3373 | 0.4419 | 0.8257 |
| 7️⃣ **AdaBoost (Decision Tree)** | 0.8092 | 0.6509 | 0.3254 | 0.4339 | 0.8113 |
| 8️⃣ **Bagging (Decision Tree)** | 0.8045 | 0.6264 | 0.3225 | 0.4258 | 0.8215 |
| 9️⃣ **Decision Tree** | 0.7999 | 0.6011 | 0.3254 | 0.4223 | 0.8144 |

---

### 5.2 Gestion du Déséquilibre de Classe (Sur-échantillonnage)

Fonction personnalisée `oversample_with_ratio(X, y, ratio)` :
- Sur le train split (ratio = 0.7) : Classe 0 = 2 720, Classe 1 = 1 903.
- Sur le train complet (ratio = 0.8) : Classe 0 = 3 886, Classe 1 = 3 108.

---

### 5.3 Optimisation du Seuil de Décision (Classification Threshold)

En abaissant le seuil probabiliste standard ($0.50$), on améliore significativement la détection des sinistres (Recall) :

#### Grille de seuils sur Logistic Regression (Meilleur modèle F1) :
| Seuil ($\theta$) | Accuracy | Precision | Recall | F1-Score |
|:---:|:---:|:---:|:---:|:---:|
| **0.30 (Optimal F1)** | 0.8052 | 0.5680 | **0.5562** | **0.5620** |
| **0.35** | 0.8105 | 0.5892 | 0.5178 | 0.5512 |
| **0.40** | 0.8092 | 0.5889 | 0.5000 | 0.5408 |
| **0.45** | 0.8145 | 0.6097 | 0.4852 | 0.5404 |
| **0.50** | 0.8191 | 0.6422 | 0.4408 | 0.5228 |
| **0.55** | 0.8132 | 0.6592 | 0.3491 | 0.4565 |
| **0.60** | 0.8078 | 0.7207 | 0.2367 | 0.3563 |

#### Grille de seuils sur RandomForest avec Oversampling :
- Seuil $0.50$ : Recall = $0.57$, F1 = $0.55$
- Seuil $0.45$ : Recall = $0.62$, F1 = $0.55$
- Seuil $0.40$ : Recall = $0.69$, F1 = $0.56$
- **Seuil $0.35$ (Sélectionné pour le Recall)** : **Recall = $0.751$ ($75.1\%$)**, F1 = $0.56$

---

### 5.4 Validation Croisée (Stratified K-Fold, $K=4$)

Scores moyens obtenus sur le jeu d'entraînement ($K=4$) :

| Modèle | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| **MLP** | 0.8116 | 0.6411 | 0.3680 | **0.4675** | 0.8110 |
| **LogisticRegression** | 0.8070 | 0.6170 | 0.3706 | **0.4626** | 0.8109 |
| **GradientBoosting** | 0.8153 | 0.6713 | 0.3528 | **0.4621** | 0.8181 |
| **Stacking_DT_RF_KNN** | 0.8136 | 0.6583 | 0.3553 | **0.4614** | 0.8088 |
| **RandomForest** | 0.8167 | 0.7002 | 0.3338 | **0.4507** | 0.8154 |
| **Bagging_DT** | 0.8144 | 0.6930 | 0.3249 | **0.4410** | 0.8192 |
| **AdaBoost_DT** | 0.8076 | 0.6389 | 0.3363 | **0.4399** | 0.7946 |
| **SVC_RBF** | 0.8062 | 0.6335 | 0.3274 | **0.4311** | 0.7914 |
| **DecisionTree** | 0.8042 | 0.6401 | 0.3084 | **0.4128** | 0.8105 |

---

## 💻 Installation & Exécution

### 1. Cloner le dépôt
```bash
git clone https://github.com/YOUR_USERNAME/insurance-claims-prediction.git
cd insurance-claims-prediction
```

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 3. Lancer le notebook
```bash
jupyter notebook Projet_final_final.ipynb
```

---

## 📁 Structure du Projet

```text
projet_ml_academic/
├── Projet_final_final.ipynb   # 📓 Notebook Jupyter principal (EDA, Preprocessing, Modélisation, CV)
├── insurance.xlsx             # 📊 Dataset complet (Sheets: 'train' et 'test')
├── requirements.txt           # 📦 Dépendances Python du projet
├── .gitignore                 # 🚫 Fichiers ignorés par Git
└── README.md                  # 📄 Documentation exhaustive du projet
```

---

## 🛠️ Stack Technique
- **Python 3.10+**
- **Data & Traitement :** `pandas`, `numpy`, `openpyxl`
- **Machine Learning & Métriques :** `scikit-learn` (`StandardScaler`, `QuantileTransformer`, `KBinsDiscretizer`, `SimpleImputer`, `StratifiedKFold`, `LeaveOneOut`, `StackingClassifier`, `RandomForestClassifier`, etc.)
- **Visualisations :** `matplotlib`, `seaborn`

---

## 📄 Licence
Projet sous licence libre [MIT](LICENSE).
