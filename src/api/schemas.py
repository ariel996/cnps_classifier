"""
Schémas Pydantic pour les requêtes et réponses de l'API CNPS.
"""
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


# -----------------------------------------------------------------------
# Réponses
# -----------------------------------------------------------------------

class PredictionResult(BaseModel):
    """Résultat de classification pour un document."""
    filename: str = Field(..., description="Nom du fichier soumis")
    label: str = Field(..., description="Classe prédite")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Score de confiance (0-1)")
    keywords: List[str] = Field(default_factory=list, description="Mots-clés détectés")
    model_used: str = Field(..., description="Modèle utilisé pour la prédiction")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class BatchPredictionResult(BaseModel):
    """Résultat de classification pour plusieurs documents."""
    results: List[PredictionResult]
    total: int
    success: int
    errors: int


class ClassesResponse(BaseModel):
    """Liste des classes supportées."""
    classes: List[str]
    total: int


class HealthResponse(BaseModel):
    """Statut de l'API."""
    status: str
    model_loaded: bool
    model_type: str
    version: str = "1.0.0"


class FeedbackRequest(BaseModel):
    """Correction manuelle d'une prédiction (active learning)."""
    filename: str = Field(..., description="Nom du fichier concerné")
    predicted_label: str = Field(..., description="Classe prédite par le modèle")
    correct_label: str = Field(..., description="Classe réelle fournie par l'opérateur")
    confidence: Optional[float] = Field(None, description="Score de confiance de la prédiction")
    comment: Optional[str] = Field(None, max_length=500)


class FeedbackResponse(BaseModel):
    """Accusé de réception du feedback."""
    message: str
    feedback_id: str
    stored: bool


class ErrorResponse(BaseModel):
    """Réponse d'erreur standardisée."""
    error: str
    detail: Optional[str] = None