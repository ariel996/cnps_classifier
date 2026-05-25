Tu es un développeur senior Python spécialisé en Machine Learning et NLP (traitement automatique du langage naturel). Je veux que tu m'aides à construire de A à Z une application de **classification automatique de documents administratifs** pour la CNPS (Caisse Nationale de Prévoyance Sociale) du Cameroun.

---

## CONTEXTE DU PROJET

La CNPS traite chaque jour des centaines de documents papier et numériques (PDFs, images scannées, formulaires) dans plusieurs langues : français principalement, parfois anglais. Ces documents doivent être triés manuellement, ce qui est lent et source d'erreurs. L'objectif est d'automatiser cette classification par IA.

---
## Package a installer
pip install pymupdf pytesseract easyocr scikit-learn \
    transformers datasets torch fastapi uvicorn \
    streamlit pandas numpy Pillow opencv-python

## CLASSES DE DOCUMENTS À CLASSIFIER

1. acte_naissance
2. formulaire_pension_retraite
3. declaration_accident_travail
4. certificat_medical
5. fiche_immatriculation
6. bulletin_salaire
7. acte_mariage_deces
8. demande_remboursement_soins
9. attestation_travail
10. formulaire_invalidite_deces
11. autre (classe fourre-tout pour les documents non reconnus)

---

## CE QUE JE VEUX QUE TU RÉALISES

### 1. PIPELINE COMPLET DE DONNÉES
- Extraction de texte depuis PDF (PyMuPDF), images scannées (Tesseract OCR + EasyOCR)
- Preprocessing NLP : nettoyage, normalisation du texte, gestion des caractères spéciaux, stopwords français
- Stratégie d'augmentation des données pour compenser le faible volume initial par classe
- Construction d'un dataset structuré avec labels

### 2. MODÉLISATION ML/NLP (plusieurs approches)
- Baseline : TF-IDF + SVM / LogisticRegression (rapide, interprétable)
- Modèle avancé : fine-tuning de CamemBERT ou XLM-RoBERTa sur les données CNPS
- Approche hybride : OCR + features visuelles (layout) si pertinent
- Gestion du déséquilibre de classes (class_weight, SMOTE textuel)
- Validation croisée, métriques : accuracy, F1-score macro/weighted, confusion matrix

### 3. ARCHITECTURE DU CODE
Organise le projet ainsi :
cnps_classifier/
├── data/
│   ├── raw/           # documents bruts par classe
│   └── processed/     # textes extraits, dataset CSV
├── src/
│   ├── ocr/           # extraction texte (PDF + images)
│   ├── preprocessing/ # nettoyage NLP
│   ├── features/      # vectorisation TF-IDF, embeddings
│   ├── models/        # entraînement, évaluation, sauvegarde
│   └── api/           # FastAPI endpoints
├── notebooks/         # exploration, EDA, visualisations
├── tests/             # tests unitaires (pytest)
├── models/            # modèles sauvegardés (.pkl, .pt)
├── app/               # frontend Streamlit
├── docker/            # Dockerfile, docker-compose
└── README.md

### 4. API REST (FastAPI)
Endpoints :
- POST /classify : reçoit un fichier (PDF ou image), retourne la classe prédite + score de confiance
- POST /classify/batch : traitement de plusieurs fichiers
- GET /classes : liste des classes supportées
- GET /health : statut de l'API
- POST /feedback : endpoint pour corriger une prédiction (boucle active learning)

### 5. INTERFACE UTILISATEUR (Streamlit)
- Upload drag-and-drop de documents
- Affichage du document + prédiction + score de confiance
- Historique des classifications
- Tableau de bord avec statistiques

### 6. ASPECTS SPÉCIFIQUES AU CONTEXTE CAMEROUN
- Gestion des documents bilingues (français/anglais)
- Robustesse aux scans de mauvaise qualité (preprocessing d'image : contraste, deskewing)
- Vocabulaire métier CNPS : intègre un lexique de mots-clés discriminants par classe
- Prise en compte des noms propres et lieux camerounais (NER adapté)

### 7. DÉPLOIEMENT
- Dockerfile et docker-compose pour containerisation
- Guide de déploiement sur un serveur Ubuntu local ou VPS
- Variables d'environnement, gestion des secrets

---

## FORMAT DE TA RÉPONSE

Pour chaque étape, fournis :
- Le code Python complet, commenté en français
- Les commandes d'installation (pip install)
- Les explications des choix techniques
- Les pièges à éviter et bonnes pratiques
- Des exemples de sortie attendue

Commence par l'étape 1 (pipeline OCR + preprocessing), puis attends ma validation avant de passer à l'étape suivante. Pose-moi des questions si tu as besoin de précisions sur le contexte CNPS.