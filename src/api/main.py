"""
Point d'entrée de l'API FastAPI CNPS.

Démarrage :
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

Documentation interactive :
    http://localhost:8000/docs   (Swagger UI)
    http://localhost:8000/redoc  (ReDoc)

Variables d'environnement :
    MODEL_PATH   : chemin vers le modèle sauvegardé (défaut: models/baseline_svm.pkl)
    MODEL_TYPE   : "baseline" ou "transformer" (défaut: baseline)
    FEEDBACK_CSV : chemin du CSV de feedback (défaut: data/processed/feedback.csv)
    LOG_LEVEL    : niveau de log (défaut: INFO)
"""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.api.classifier_service import ClassifierService

# -----------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# Lifespan (chargement du modèle au démarrage)
# -----------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle au démarrage de l'API, libère les ressources à l'arrêt."""
    logger.info("Démarrage de l'API CNPS…")
    svc = ClassifierService.get_instance()
    svc.load_model()          # charge depuis MODEL_PATH / MODEL_TYPE
    logger.info("API prête. Modèle chargé : %s", svc.model_loaded)
    yield
    logger.info("Arrêt de l'API CNPS.")


# -----------------------------------------------------------------------
# Application FastAPI
# -----------------------------------------------------------------------

app = FastAPI(
    title="CNPS Document Classifier API",
    description=(
        "API de classification automatique de documents administratifs "
        "pour la Caisse Nationale de Prévoyance Sociale (CNPS) du Cameroun.\n\n"
        "**Classes supportées** : acte_naissance, bulletin_salaire, certificat_medical, "
        "declaration_accident_travail, fiche_immatriculation, formulaire_pension_retraite, "
        "acte_mariage_deces, demande_remboursement_soins, attestation_travail, "
        "formulaire_invalidite_deces, autre."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — à restreindre en production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # restreindre à l'URL du frontend en production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inclusion des routes
app.include_router(router, prefix="")


# -----------------------------------------------------------------------
# Gestionnaire d'erreurs global
# -----------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("Erreur non gérée : %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Erreur interne du serveur", "detail": str(exc)},
    )