"""
Routes FastAPI — Endpoints de l'API CNPS.

Endpoints :
- POST /classify        : classification d'un fichier (PDF ou image)
- POST /classify/batch  : classification de plusieurs fichiers
- GET  /classes         : liste des classes supportées
- GET  /health          : statut de l'API
- POST /feedback        : correction d'une prédiction (active learning)
"""
import asyncio
import logging
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from src.api.classifier_service import ClassifierService, SUPPORTED_EXTENSIONS
from src.api.schemas import (
    BatchPredictionResult,
    ClassesResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictionResult,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Classes supportées (ordre canonique CNPS)
CLASSES = [
    "acte_naissance",
    "formulaire_pension_retraite",
    "declaration_accident_travail",
    "certificat_medical",
    "fiche_immatriculation",
    "bulletin_salaire",
    "acte_mariage_deces",
    "demande_remboursement_soins",
    "attestation_travail",
    "formulaire_invalidite_deces",
    "autre",
]

# Taille maximale d'un fichier uploadé : 20 Mo
MAX_FILE_SIZE = 20 * 1024 * 1024


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _get_service() -> ClassifierService:
    return ClassifierService.get_instance()


def _validate_file(file: UploadFile) -> None:
    """Valide l'extension et la taille du fichier."""
    import os
    ext = os.path.splitext(file.filename or "")[-1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Format '{ext}' non supporté. Acceptés : {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )


# -----------------------------------------------------------------------
# GET /health
# -----------------------------------------------------------------------

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Statut de l'API",
    tags=["système"],
)
async def health():
    """Vérifie que l'API est opérationnelle et indique si un modèle est chargé."""
    svc = _get_service()
    return HealthResponse(
        status="ok",
        model_loaded=svc.model_loaded,
        model_type=svc._model_type,
    )


# -----------------------------------------------------------------------
# GET /classes
# -----------------------------------------------------------------------

@router.get(
    "/classes",
    response_model=ClassesResponse,
    summary="Liste des classes de documents",
    tags=["classification"],
)
async def get_classes():
    """Retourne la liste des 11 classes de documents CNPS supportées."""
    return ClassesResponse(classes=CLASSES, total=len(CLASSES))


# -----------------------------------------------------------------------
# POST /classify
# -----------------------------------------------------------------------

@router.post(
    "/classify",
    response_model=PredictionResult,
    summary="Classifier un document",
    tags=["classification"],
    responses={
        400: {"description": "Fichier illisible ou texte trop court"},
        415: {"description": "Format de fichier non supporté"},
        503: {"description": "Modèle non chargé"},
    },
)
async def classify(file: UploadFile = File(..., description="Fichier PDF ou image à classifier")):
    """Reçoit un fichier (PDF ou image), extrait le texte par OCR si nécessaire,
    et retourne la classe prédite avec le score de confiance.

    **Formats acceptés** : PDF, PNG, JPG, JPEG, TIFF, BMP

    **Exemple de réponse** :
    ```json
    {
      "filename": "doc_salaire.pdf",
      "label": "bulletin_salaire",
      "confidence": 0.94,
      "keywords": ["salaire", "brut", "cotisation"],
      "model_used": "baseline"
    }
    ```
    """
    _validate_file(file)

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Fichier trop volumineux ({len(content) // 1024} Ko). Maximum : 20 Mo.",
        )

    svc = _get_service()
    if not svc.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Aucun modèle chargé. Entraînez un modèle avec 'python -m src.models.train'.",
        )

    try:
        label, confidence, keywords = svc.predict(content, file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.exception("Erreur inattendue lors de la classification de '%s'", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur interne : {exc}",
        )

    return PredictionResult(
        filename=file.filename,
        label=label,
        confidence=confidence,
        keywords=keywords,
        model_used=svc._model_type,
    )


# -----------------------------------------------------------------------
# POST /classify/batch
# -----------------------------------------------------------------------

@router.post(
    "/classify/batch",
    response_model=BatchPredictionResult,
    summary="Classifier plusieurs documents",
    tags=["classification"],
    responses={
        503: {"description": "Modèle non chargé"},
    },
)
async def classify_batch(
    files: List[UploadFile] = File(..., description="Liste de fichiers PDF ou images"),
):
    """Traite plusieurs fichiers en parallèle et retourne une liste de prédictions.

    Les fichiers invalides ou illisibles sont ignorés (comptés dans `errors`).
    """
    svc = _get_service()
    if not svc.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Aucun modèle chargé.",
        )

    results, errors = [], 0

    async def _process_one(f: UploadFile) -> None:
        nonlocal errors
        try:
            _validate_file(f)
            content = await f.read()
            label, confidence, keywords = svc.predict(content, f.filename)
            results.append(PredictionResult(
                filename=f.filename,
                label=label,
                confidence=confidence,
                keywords=keywords,
                model_used=svc._model_type,
            ))
        except HTTPException:
            errors += 1
            logger.warning("Fichier ignoré (format invalide) : %s", f.filename)
        except Exception as exc:
            errors += 1
            logger.error("Erreur sur '%s' : %s", f.filename, exc)

    await asyncio.gather(*[_process_one(f) for f in files])

    return BatchPredictionResult(
        results=results,
        total=len(files),
        success=len(results),
        errors=errors,
    )


# -----------------------------------------------------------------------
# POST /feedback
# -----------------------------------------------------------------------

@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Corriger une prédiction",
    tags=["active learning"],
    status_code=status.HTTP_201_CREATED,
)
async def feedback(body: FeedbackRequest):
    """Enregistre la correction d'une prédiction par un opérateur CNPS.

    Ces corrections sont stockées dans `data/processed/feedback.csv` et
    pourront être utilisées pour ré-entraîner le modèle (boucle active learning).

    **Exemple** : le modèle a prédit `autre` mais le document est en réalité
    un `certificat_medical` → soumettre ce feedback améliore le modèle.
    """
    if body.correct_label not in CLASSES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Classe inconnue : '{body.correct_label}'. Classes valides : {CLASSES}",
        )

    svc = _get_service()
    feedback_id = svc.save_feedback(
        filename=body.filename,
        predicted_label=body.predicted_label,
        correct_label=body.correct_label,
        confidence=body.confidence,
        comment=body.comment,
    )

    return FeedbackResponse(
        message="Feedback enregistré. Merci pour votre contribution.",
        feedback_id=feedback_id,
        stored=True,
    )