"""
Extraction de texte depuis des images (PNG, JPG, TIFF…).

Pipeline :
1. Preprocessing d'image  : niveaux de gris → CLAHE → débruitage
   → binarisation Otsu → deskewing.
2. OCR Tesseract (rapide, fra+eng).
3. Fallback EasyOCR si Tesseract retourne moins de 50 caractères.

Adapté aux scans CNPS de qualité variable (photocopies, photos de documents).
"""
import logging
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import pytesseract
from PIL import Image

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Configuration OCR
# -----------------------------------------------------------------------
TESSERACT_LANG = "fra+eng"          # français + anglais
TESSERACT_CONFIG = "--psm 3 --oem 3"  # layout auto, moteur LSTM
EASYOCR_LANGS = ["fr", "en"]
MIN_TESS_LEN = 50                   # seuil pour déclencher le fallback EasyOCR


class ImageExtractor:
    """Extrait le texte d'une image avec preprocessing et OCR hybride.

    Exemple d'utilisation ::

        ext = ImageExtractor()
        texte = ext.extract("data/raw/certificat_medical/scan01.jpg")
        print(texte[:200])
    """

    def __init__(
        self,
        use_easyocr: bool = True,
        tesseract_cmd: Union[str, None] = None,
    ):
        """
        Args:
            use_easyocr: active EasyOCR comme fallback (recommandé).
            tesseract_cmd: chemin vers tesseract.exe si non dans le PATH.
                           Exemple Windows : r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
        """
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        self._easyocr_reader = None
        self.use_easyocr = use_easyocr

    # ------------------------------------------------------------------
    # Lazy-init EasyOCR (modèle lourd ~200 Mo)
    # ------------------------------------------------------------------

    @property
    def easyocr_reader(self):
        """Initialise EasyOCR à la première utilisation."""
        if self._easyocr_reader is None:
            import easyocr  # import tardif pour ne pas ralentir le démarrage
            logger.info("Chargement du modèle EasyOCR (première utilisation)…")
            self._easyocr_reader = easyocr.Reader(EASYOCR_LANGS, gpu=False)
        return self._easyocr_reader

    # ------------------------------------------------------------------
    # Preprocessing d'image
    # ------------------------------------------------------------------

    def preprocess(self, image: Union[Image.Image, np.ndarray]) -> np.ndarray:
        """Améliore la qualité d'une image pour l'OCR.

        Étapes appliquées :
        1. Conversion en niveaux de gris
        2. Amélioration adaptative du contraste (CLAHE)
        3. Débruitage (NlMeans)
        4. Binarisation Otsu
        5. Redressement (deskewing)

        Args:
            image: image PIL ou tableau NumPy RGB/BGR.

        Returns:
            Image binarisée et redressée (NumPy uint8).
        """
        # Conversion PIL → NumPy RGB si nécessaire
        if isinstance(image, Image.Image):
            img = np.array(image.convert("RGB"))
        else:
            img = image.copy()

        # 1. Niveaux de gris
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # 2. CLAHE — améliore le contraste local sans sur-exposer
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # 3. Débruitage (conserve les bords du texte)
        denoised = cv2.fastNlMeansDenoising(enhanced, h=10)

        # 4. Binarisation Otsu (seuil automatique)
        _, binary = cv2.threshold(
            denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # 5. Deskewing
        binary = self._deskew(binary)

        return binary

    @staticmethod
    def _deskew(img: np.ndarray) -> np.ndarray:
        """Corrige l'inclinaison d'un document scanné.

        Utilise la boîte englobante des pixels sombres (texte) pour estimer
        l'angle d'inclinaison et appliquer une rotation de correction.
        """
        # Pixels sombres = texte dans une image binarisée blanc/noir
        coords = np.column_stack(np.where(img < 128))
        if len(coords) < 10:
            return img  # pas assez de texte pour estimer l'angle

        angle = cv2.minAreaRect(coords)[-1]
        # minAreaRect retourne des angles entre -90 et 0
        if angle < -45:
            angle = 90 + angle  # correction pour les angles proches de 90°
        if abs(angle) < 0.5:
            return img  # inclinaison négligeable

        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            img, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        logger.debug("Deskewing : angle corrigé = %.2f°", angle)
        return rotated

    # ------------------------------------------------------------------
    # Extraction OCR
    # ------------------------------------------------------------------

    def extract(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
    ) -> str:
        """Extrait le texte d'une image.

        Stratégie :
        - Tesseract en priorité (rapide).
        - EasyOCR en fallback si Tesseract retourne moins de MIN_TESS_LEN caractères.

        Args:
            image: chemin vers l'image, objet PIL.Image ou tableau NumPy.

        Returns:
            Texte brut extrait.
        """
        # --- Chargement ---
        if isinstance(image, (str, Path)):
            pil_img = Image.open(str(image))
        elif isinstance(image, Image.Image):
            pil_img = image
        else:
            pil_img = Image.fromarray(image)

        # --- Preprocessing ---
        preprocessed = self.preprocess(pil_img)

        # --- Tesseract ---
        tess_text = pytesseract.image_to_string(
            preprocessed,
            lang=TESSERACT_LANG,
            config=TESSERACT_CONFIG,
        ).strip()

        if len(tess_text) >= MIN_TESS_LEN:
            return tess_text

        # --- Fallback EasyOCR ---
        if self.use_easyocr:
            logger.info(
                "Tesseract trop court (%d car.), passage à EasyOCR…",
                len(tess_text),
            )
            results = self.easyocr_reader.readtext(
                preprocessed, detail=0, paragraph=True
            )
            easy_text = " ".join(results).strip()
            return easy_text if easy_text else tess_text

        return tess_text