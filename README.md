# ♻️ Smart Waste MLops : Système Intégré de Valorisation des Déchets

Ce projet constitue une plateforme MLOps de bout en bout dédiée à la classification intelligente des déchets. Il a été conçu pour répondre aux exigences académiques de traçabilité, de reproductibilité et d'automatisation.

---

## 📖 1. Introduction & Objectifs

L'objectif principal est de construire un workflow MLOps complet couvrant tout le cycle de vie d'un modèle de Machine Learning (NLP), de la préparation des données au déploiement en production.

**Points clés du projet :**
- **Gestion du code** : Versionnée avec Git.
- **Versioning des données** : Traçabilité assurée par DVC.
- **Suivi d'expériences** : MLflow pour le monitoring des runs.
- **Orchestration** : Pipeline de données ZenML.
- **Optimisation** : Recherche d'hyperparamètres via Optuna.
- **Déploiement** : API FastAPI conteneurisée avec Docker et Docker Compose.
- **CI/CD** : Pipeline de test et de build avec GitLab CI.

---

## 📚 2. Glossaire des outils MLOps

Pour assurer un cycle de vie robuste au modèle, les outils suivants ont été intégrés :

*   **MLflow** : Une plateforme open-source pour gérer le cycle de vie du ML. Dans ce projet, il est utilisé pour le **tracking** (enregistrement des hyperparamètres, des métriques comme le F1-score et des modèles entraînés) afin de comparer différentes versions.
*   **Optuna** : Un framework d'**optimisation d'hyperparamètres** automatique. Il permet de tester intelligemment plusieurs combinaisons de réglages (comme la force de régularisation) pour trouver le modèle le plus performant sans intervention manuelle répétée.
*   **ZenML** : Un outil d'**orchestration de pipelines** extensible. Il permet de structurer le workflow de données et d'entraînement en étapes reproductibles, isolant le code métier de l'infrastructure de calcul.
*   **DVC (Data Version Control)** : "Git pour les données". Il permet de versionner les datasets volumineux et les modèles sans saturer le dépôt Git, en stockant les fichiers réels sur un stockage externe tout en gardant des métadonnées légères dans le code.
*   **FastAPI** : Un framework moderne et performant pour construire des **API** avec Python. Il est utilisé ici pour servir le modèle et permettre des prédictions en temps réel via des requêtes HTTP.
*   **Docker & Docker Compose** : Outils de **conteneurisation**. Docker encapsule l'application dans un environnement isolé ("conteneur") incluant toutes ses dépendances. Docker Compose permet d'orchestrer plusieurs conteneurs (l'API et le serveur MLflow) pour qu'ils fonctionnent ensemble simplement.
*   **GitLab CI** : Un service d'**Intégration Continue**. Il automatise les tests et la construction des images Docker à chaque modification du code, garantissant que le système reste fonctionnel.

---

## 📂 3. Structure et Organisation

```text
smart-waste-mlops/
├── .gitlab-ci.yml       # Pipeline d'automatisation DevOps
├── docker-compose.yml   # Orchestration multi-conteneurs (API + MLflow)
├── Dockerfile           # Recette de construction de l'image de production
├── deployment.tex       # Documentation technique LaTeX
├── requirements.txt     # Dépendances Python
│
├── data/                # Gestion des données (Tracké par DVC)
│   ├── raw/             # Sources brutes (images converties en texte)
│   └── processed/       # Dataset final consolidé
│
├── src/                 # Code Source
│   ├── data/            # Ingestion et preprocessing
│   ├── models/          # Entraînement et optimisation (MLflow + Optuna)
│   ├── inference/       # Serveur de prédiction (FastAPI)
│   ├── steps/           # Étapes modulaires pour ZenML
│   └── pipelines/       # Définition des workflows ZenML
│
└── models/              # Artefacts exportés (Modèles & Vectoriseurs)
```

---

## 🛠️ 4. Détails Techniques & Démarche

### 4.1 Pipeline de Données (DVC & Preprocessing)
La démarche commence par la conversion de la structure d'images du dataset *Garbage Classification* en un format textuel. 
- **Code** : `src/data/make_dataset.py`
- **Détails** : Le script parcourt les dossiers, associe les labels et génère `waste_text_v1.csv`.
- **DVC** : Les fichiers volumineux dans `data/` sont trackés par DVC pour éviter de saturer Git, permettant des commandes comme `dvc push` et `dvc pull` pour la reproductibilité.

### 4.2 Suivi d'Expériences (MLflow)
Chaque entraînement est enregistré dans un serveur MLflow local.
- **Code** : `src/models/train.py`
- **Logs** : Nous enregistrons le type de modèle (Régression Logistique), le `f1_macro` et les artefacts (fichiers `.joblib`).
- **Visualisation** : Accessible via `mlflow ui`.

### 4.3 Optimisation des Hyperparamètres (Optuna)
Pour améliorer la baseline, nous utilisons Optuna pour trouver le meilleur paramètre de régularisation `C`.
- **Code** : `src/models/optimize.py`
- **Méthode** : 10 essais (trials) sont réalisés pour maximiser le F1-score. Le meilleur modèle est ensuite automatiquement loggé dans MLflow.

### 4.4 Orchestration ZenML
ZenML permet de structurer le workflow en étapes reproductibles.
- **Flow** : `load_data` ➔ `train_model`.
- **Avantage** : Permet de changer de "stack" (local vers cloud) sans modifier le code métier.

### 4.5 Déploiement (FastAPI & Docker)
Le modèle est servi via une API REST.
- **Inférence** : `src/inference/app.py` charge le modèle et expose une route `/predict`.
- **Docker** : Le `Dockerfile` assure que l'environnement est identique partout.
- **Docker Compose** : Lance simultanément l'API et le serveur MLflow pour une stack complète.

---

## 🚀 5. Guide d'Exécution

### Installation
```bash
pip install -r requirements.txt
```

### Entraînement et Optimisation
1. **Générer le dataset** : `python src/data/make_dataset.py`
2. **Lancer l'optimisation** : `python src/models/optimize.py`
3. **Entraînement final** : `python src/models/train.py`

### Déploiement Local
```bash
docker-compose up --build
```
L'API sera disponible sur `http://localhost:8000`.

### Test de l'Inférence
Envoyer une requête POST sur `/predict` :
```json
{
  "text": "bouteille en plastique écrasée"
}
```

---

## 📊 6. Livrables pour le Jury
1. **Dépôt Git** : Propre, structuré avec branches et tags.
2. **Preuve MLflow** : Dossier `mlruns/` contenant les comparaisons.
3. **Preuve DVC** : Fichiers `.dvc` présents à la racine des dossiers data.
4. **Stack Docker** : Fonctionnelle via `docker-compose`.
5. **Rapport LaTeX** : Fichier `deployment.tex` expliquant les choix techniques.

---
*Projet réalisé dans le cadre du module MLOps 2025-26 - Dr. Salah Gontara*
