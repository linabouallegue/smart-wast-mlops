# ♻️ Smart Waste MLOps : Système Intégré de Valorisation des Déchets

Ce projet constitue une plateforme MLOps de bout en bout dédiée à la classification intelligente des déchets. Il a été conçu pour répondre aux exigences académiques de traçabilité, de reproductibilité et d'automatisation.

---

## 📖 1. Introduction & Objectifs

L'objectif principal est de construire un workflow MLOps complet couvrant tout le cycle de vie d'un modèle de Machine Learning (NLP), de la préparation des données au déploiement en production.

**Points clés du projet :**

- **Gestion du code** : Versionnée avec Git.
- **Versioning des données** : Traçabilité assurée par **DVC**.
- **Suivi d'expériences** : **MLflow** pour le monitoring des runs et la gestion des modèles.
- **Orchestration** : Pipeline de données **ZenML**.
- **Optimisation** : Recherche d'hyperparamètres via **Optuna**.
- **Déploiement** : API **FastAPI** conteneurisée avec **Docker** et **Docker Compose**.
- **CI/CD** : Pipeline de test et de build automatisé avec **GitHub Actions**.

---

## 📚 2. Architecture Technique & Flux MLOps

```mermaid
graph TD
    A[Dataset Raw] -->|DVC| B(Preprocessing)
    B -->|src/data/make_dataset.py| C[waste_text_v1.csv]
    C -->|ZenML| D{Training Pipeline}
    D -->|src/models/optimize.py| E[Optuna Hyperparams]
    E -->|src/models/train.py| F[Modèle Final]
    F -->|MLflow| G[Model Registry / artifacts]
    G -->|joblib.load| H[FastAPI Service]
    H -->|Docker| I[Production API]
```

### 🛠️ Glossaire des outils

- **MLflow** : Centralise les métriques (F1-score) et les artefacts (`model.joblib`).

- **Optuna** : Automatise la recherche du meilleur paramètre de régularisation `C`.
- **ZenML** : Orchestre les étapes `load_data` et `train_model` dans un pipeline reproductible.
- **DVC** : Versionne les dossiers `data/raw` et `data/processed`.
- **FastAPI** : Sert le modèle optimisé via une interface REST asynchrone.

---

## 📂 3. Structure du Projet

```text
smart-waste-mlops/
├── assets/captures/     # Captures d'écran réelles du système
├── data/                # Gestion des données (Tracké par DVC)
│   ├── raw/             # Sources brutes (images converties)
│   └── processed/       # Dataset final (4 classes : plastique, papier, verre, autre)
├── src/                 # Code Source
│   ├── data/            # Ingestion : make_dataset.py
│   ├── models/          # optimze.py & train.py
│   ├── inference/       # app.py (chargement dynamique des artefacts)
│   ├── steps/           # Étapes ZenML (load & train)
│   └── pipelines/       # training_pipeline.py
├── run_pipeline.py      # Script de lancement ZenML
├── .github/workflows/   # CI/CD Pipeline (GitHub Actions)
├── docker-compose.yml   # API + MLflow Tracking Server
└── requirements.txt      # Dépendances (incluant ZenML & DVC)
```

---

## 🛠️ 4. Détails d'Implémentation

### 4.1 Préparation des Données & DVC

Le dataset est consolidé en 4 catégories principales via un mapping précis :

- **Plastique** : (plastic)
- **Papier** : (paper, cardboard)
- **Verre** : (glass)
- **Autre** : (metal, trash)

### 4.2 Suivi & Optimisation (MLflow + Optuna)

L'optimisation via Optuna gère plusieurs expérimentations visibles dans l'interface MLflow.

- **Expériences** : `Waste_Classification` et `Waste_Classification_Optuna`.
- **Artefacts** : Le modèle final est enregistré pour être utilisé par l'API.

![Liste des Expériences MLflow](assets/captures/mlflow_experiments_list.png)

#### Résultats d'Optimisation Optuna

Optuna teste intelligemment les plages de paramètres pour trouver le meilleur compromis de performance.

![Runs d'optimisation Optuna](assets/captures/mlflow_optuna_runs.png)

### 4.3 Service d'Inférence (FastAPI)

L'API est interactive et permet de tester des prédictions en temps réel via Swagger UI.

![Test de prédiction API](assets/captures/api_predict_example.png)

---

## 🚀 5. Exécution Rapide

### Installation

```bash
pip install -r requirements.txt
```

### Flow Complet

1. **DVC Pull** : `dvc pull` (récupérer les données).
2. **Preprocessing** : `python src/data/make_dataset.py`.
3. **Optimiser** : `python src/models/optimize.py`.
4. **Entraîner** : `python src/models/train.py`.
5. **ZenML** : `python run_pipeline.py`.

### Déploiement Docker

```bash
docker-compose up --build
```

---

## 📊 6. Pipelines CI/CD

Le pipeline **GitHub Actions** automatise la validation et la construction de l'image à chaque commit.

1. **Stage Test** : Vérification de la syntaxe des scripts Python.
2. **Stage Build** : Création de l'image Docker `smart-waste-api`.

---
*Projet réalisé dans le cadre du module MLOps 2025-26 - Dr. Salah Gontara*
