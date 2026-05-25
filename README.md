# CNPS Document Classifier

Classification automatique de documents administratifs pour la
**Caisse Nationale de Prévoyance Sociale (CNPS)** du Cameroun.

## Classes supportées (11)

| Code | Libellé |
|---|---|
| `acte_naissance` | Acte de naissance |
| `formulaire_pension_retraite` | Formulaire pension / retraite |
| `declaration_accident_travail` | Déclaration accident de travail |
| `certificat_medical` | Certificat médical |
| `fiche_immatriculation` | Fiche d'immatriculation |
| `bulletin_salaire` | Bulletin de salaire |
| `acte_mariage_deces` | Acte de mariage / décès |
| `demande_remboursement_soins` | Demande de remboursement de soins |
| `attestation_travail` | Attestation de travail |
| `formulaire_invalidite_deces` | Formulaire invalidité / décès |
| `autre` | Autre document |

---

## Installation locale (développement)

### Prérequis

- Python 3.11+
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) avec les langues `fra` et `eng`
- (Optionnel) GPU CUDA pour le fine-tuning transformer

```bash
# 1. Cloner le projet
git clone <url-du-depot>
cd cnps_classifier

# 2. Créer l'environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. (Windows) Indiquer le chemin de Tesseract si nécessaire
# Dans src/ocr/image_extractor.py ou via variable d'environnement :
# TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"
```

---

## Utilisation

### Étape 1 — Préparer les données

Placer les documents dans `data/raw/<nom_classe>/` :

```
data/raw/
├── bulletin_salaire/
│   ├── doc1.pdf
│   └── scan1.jpg
├── certificat_medical/
│   └── cert1.pdf
└── ...
```

Lancer le pipeline :

```bash
python -m src.pipeline --target 100
# → génère data/processed/dataset.csv
```

### Étape 2 — Entraîner le modèle

```bash
# Baseline rapide (TF-IDF + SVM)
python -m src.models.train --model baseline --baseline-type svm

# Modèle avancé (XLM-RoBERTa — GPU recommandé)
python -m src.models.train --model transformer --model-name xlm-roberta
```

### Étape 3 — Démarrer l'API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
# Documentation : http://localhost:8000/docs
```

### Étape 4 — Démarrer l'interface

```bash
streamlit run app/main.py
# Interface : http://localhost:8501
```

### Tests

```bash
pytest tests/ -v
```

---

## Déploiement Docker

### Démarrage rapide

```bash
# 1. Copier et adapter les variables d'environnement
cp docker/.env.example .env

# 2. Construire et démarrer tous les services
docker compose -f docker/docker-compose.yml up --build -d

# 3. Vérifier que les services sont opérationnels
docker compose -f docker/docker-compose.yml ps
```

**Accès :**
- Interface Streamlit : `http://localhost:8501`
- API FastAPI (Swagger) : `http://localhost:8000/docs`

### Déploiement sur serveur Ubuntu (VPS)

```bash
# ── Sur le serveur ─────────────────────────────────────────────────

# 1. Installer Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
newgrp docker

# 2. Installer Docker Compose plugin
sudo apt-get install -y docker-compose-plugin

# 3. Cloner le projet
git clone <url-du-depot> /opt/cnps_classifier
cd /opt/cnps_classifier

# 4. Configurer les variables d'environnement
cp docker/.env.example .env
nano .env   # adapter MODEL_TYPE, ports, etc.

# 5. Entraîner le modèle localement et copier le .pkl sur le serveur
#    OU entraîner directement sur le serveur :
docker compose -f docker/docker-compose.yml run --rm api \
    python -m src.models.train --model baseline

# 6. Démarrer en production
docker compose -f docker/docker-compose.yml up -d

# 7. Activer le reverse proxy Nginx (optionnel)
#    Décommenter le service nginx dans docker-compose.yml
#    Placer les certificats SSL dans docker/nginx/certs/
```

### Commandes utiles

```bash
# Voir les logs en temps réel
docker compose -f docker/docker-compose.yml logs -f

# Logs d'un seul service
docker compose -f docker/docker-compose.yml logs -f api

# Redémarrer un service sans rebuild
docker compose -f docker/docker-compose.yml restart streamlit

# Mettre à jour après un changement de code
docker compose -f docker/docker-compose.yml up --build -d

# Arrêter tous les services
docker compose -f docker/docker-compose.yml down

# Supprimer aussi les volumes (ATTENTION : efface les modèles et données)
docker compose -f docker/docker-compose.yml down -v
```

### Gestion des modèles en production

Les modèles sont stockés dans un volume Docker `models_vol` persistant.
Pour mettre à jour le modèle sans reconstruire l'image :

```bash
# Copier un modèle entraîné localement vers le serveur
scp models/baseline_svm.pkl user@serveur:/tmp/

# L'injecter dans le volume Docker
docker cp /tmp/baseline_svm.pkl cnps_api:/app/models/baseline_svm.pkl

# Redémarrer l'API pour recharger le modèle
docker compose -f docker/docker-compose.yml restart api
```

---

## Architecture

```
cnps_classifier/
├── data/
│   ├── raw/           # documents bruts par classe (non versionné)
│   └── processed/     # dataset.csv, feedback.csv
├── src/
│   ├── ocr/           # extraction texte (PDF + images)
│   ├── preprocessing/ # nettoyage NLP + augmentation
│   ├── features/      # vectorisation TF-IDF
│   ├── models/        # entraînement, évaluation, sauvegarde
│   ├── api/           # FastAPI endpoints
│   └── pipeline.py    # orchestrateur données
├── app/               # interface Streamlit
│   ├── main.py
│   ├── pages/
│   └── utils/
├── docker/            # Dockerfiles, docker-compose, nginx
├── tests/             # tests unitaires pytest
├── models/            # modèles sauvegardés (.pkl, répertoires HF)
├── notebooks/         # exploration et visualisations
├── requirements.txt
└── README.md
```

---

## Variables d'environnement

| Variable | Défaut | Description |
|---|---|---|
| `MODEL_PATH` | `models/baseline_svm.pkl` | Chemin vers le modèle chargé par l'API |
| `MODEL_TYPE` | `baseline` | `baseline` ou `transformer` |
| `FEEDBACK_CSV` | `data/processed/feedback.csv` | Fichier de corrections opérateurs |
| `LOG_LEVEL` | `INFO` | Niveau de log (`DEBUG`, `INFO`, `WARNING`) |
| `CNPS_API_URL` | `http://localhost:8000` | URL de l'API (utilisée par Streamlit) |
| `API_HOST_PORT` | `8000` | Port exposé sur l'hôte pour l'API |
| `STREAMLIT_HOST_PORT` | `8501` | Port exposé sur l'hôte pour Streamlit |