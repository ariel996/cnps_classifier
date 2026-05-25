"""
Service de classification — couche métier entre les routes FastAPI et les modèles.

Gère :
- Chargement paresseux du modèle (baseline ou transformer)
- Extraction de texte (PDF / image) en mémoire depuis les bytes uploadés
- Nettoyage NLP + prédiction + extraction de mots-clés
- Journalisation des feedbacks dans un CSV (active learning)
"""
import csv
import io
import logging
import os
import uuid
from pathlib import Path
from typing import Optional, Tuple

from src.ocr.image_extractor import ImageExtractor
from src.ocr.pdf_extractor import PDFExtractor
from src.preprocessing.text_cleaner import TextCleaner
from src.models.baseline import BaselineClassifier

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Constantes
# -----------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}

FEEDBACK_CSV = Path(os.getenv("FEEDBACK_CSV", "data/processed/feedback.csv"))

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/baseline_svm.pkl"))
MODEL_TYPE = os.getenv("MODEL_TYPE", "baseline")  # "baseline" ou "transformer"


# -----------------------------------------------------------------------
# Service singleton
# -----------------------------------------------------------------------

class ClassifierService:
    """Service de classification (chargé une seule fois au démarrage de l'API).

    Instancier via ClassifierService.get_instance() pour bénéficier du singleton.
    """

    _instance: Optional["ClassifierService"] = None

    def __init__(self):
        self._model = None
        self._model_type: str = MODEL_TYPE
        self._model_path: Path = MODEL_PATH

        # Composants OCR et NLP
        self._image_extractor = ImageExtractor(use_easyocr=True)
        self._pdf_extractor = PDFExtractor(ocr_fallback=self._image_extractor)
        self._cleaner = TextCleaner(remove_stopwords=False)

        # Fichier de feedback (active learning)
        FEEDBACK_CSV.parent.mkdir(parents=True, exist_ok=True)
        if not FEEDBACK_CSV.exists():
            with open(FEEDBACK_CSV, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    ["feedback_id", "filename", "predicted_label",
                     "correct_label", "confidence", "comment", "timestamp"]
                )

    @classmethod
    def get_instance(cls) -> "ClassifierService":
        """Retourne l'instance singleton (crée si nécessaire)."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # Chargement du modèle
    # ------------------------------------------------------------------

    def load_model(
        self,
        model_path: Optional[Path] = None,
        model_type: Optional[str] = None,
    ) -> None:
        """Charge le modèle depuis le disque.

        Args:
            model_path: chemin vers le fichier modèle (.pkl pour baseline,
                        répertoire pour transformer).
            model_type: "baseline" ou "transformer".
        """
        path = model_path or self._model_path
        mtype = model_type or self._model_type

        logger.info("Chargement du modèle '%s' depuis '%s'…", mtype, path)
        try:
            if mtype == "baseline":
                self._model = BaselineClassifier.load(path)
            elif mtype == "transformer":
                from src.models.transformer_model import TransformerClassifier
                self._model = TransformerClassifier.load(path)
            else:
                raise ValueError(f"model_type inconnu : {mtype}")
            self._model_type = mtype
            logger.info("Modèle chargé avec succès.")
        except FileNotFoundError:
            logger.warning(
                "Modèle introuvable : '%s'. L'API démarre sans modèle chargé.", path
            )

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------
    # Extraction de texte depuis bytes (upload mémoire)
    # ------------------------------------------------------------------

    def _extract_from_bytes(self, content: bytes, filename: str) -> str:
        """Extrait le texte d'un fichier reçu en mémoire.

        Args:
            content: contenu binaire du fichier.
            filename: nom du fichier (pour détecter l'extension).

        Returns:
            Texte brut extrait.
        """
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Format non supporté : '{suffix}'. "
                f"Formats acceptés : {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        if suffix == ".pdf":
            # Écriture temporaire en mémoire via fitz
            import fitz
            doc = fitz.open(stream=content, filetype="pdf")
            pages = []
            for page in doc:
                text = page.get_text("text").strip()
                if len(text) >= 50:
                    pages.append(text)
                else:
                    # Page scannée → OCR
                    import PIL.Image
                    pix = page.get_pixmap(dpi=300)
                    img = PIL.Image.open(io.BytesIO(pix.tobytes("png")))
                    pages.append(self._image_extractor.extract(img))
            doc.close()
            return "\n".join(pages)
        else:
            # Image
            from PIL import Image
            img = Image.open(io.BytesIO(content))
            return self._image_extractor.extract(img)

    # ------------------------------------------------------------------
    # Prédiction
    # ------------------------------------------------------------------

    def predict(self, content: bytes, filename: str) -> Tuple[str, float, list]:
        """Extrait, nettoie et classifie un document.

        Args:
            content: contenu binaire du fichier uploadé.
            filename: nom du fichier.

        Returns:
            Tuple (label, confidence, keywords).

        Raises:
            RuntimeError: si le modèle n'est pas chargé.
            ValueError: si le format de fichier n'est pas supporté.
        """
        if not self.model_loaded:
            raise RuntimeError(
                "Aucun modèle chargé. Entraînez un modèle avec 'python -m src.models.train' "
                "puis rechargez l'API."
            )

        # 1. Extraction OCR
        raw_text = self._extract_from_bytes(content, filename)

        # 2. Nettoyage NLP
        clean_text = self._cleaner.clean(raw_text)
        if len(clean_text) < 10:
            raise ValueError("Texte extrait trop court — document illisible ou vide.")

        # 3. Prédiction
        label, confidence = self._model.predict(clean_text)

        # 4. Mots-clés discriminants
        keywords = self._cleaner.extract_keywords(clean_text, label)

        return label, confidence, keywords

    # ------------------------------------------------------------------
    # Feedback (active learning)
    # ------------------------------------------------------------------

    def save_feedback(
        self,
        filename: str,
        predicted_label: str,
        correct_label: str,
        confidence: Optional[float],
        comment: Optional[str],
    ) -> str:
        """Enregistre une correction manuelle dans le CSV de feedback.

        Args:
            filename: nom du document concerné.
            predicted_label: classe prédite par le modèle.
            correct_label: classe réelle fournie par l'opérateur.
            confidence: score de confiance de la prédiction originale.
            comment: commentaire libre de l'opérateur.

        Returns:
            Identifiant unique du feedback.
        """
        from datetime import datetime

        feedback_id = str(uuid.uuid4())[:8]
        with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                feedback_id,
                filename,
                predicted_label,
                correct_label,
                confidence or "",
                comment or "",
                datetime.utcnow().isoformat(),
            ])
        logger.info(
            "Feedback enregistré [%s] : '%s' → '%s'",
            feedback_id, predicted_label, correct_label,
        )
        return feedback_id