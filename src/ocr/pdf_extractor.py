"""
Extraction de texte depuis des fichiers PDF via PyMuPDF (fitz).

Stratégie :
- Si une page contient du texte natif (PDF non scanné) → extraction directe.
- Si la page est une image scannée → fallback sur ImageExtractor (OCR).
"""
import io
import logging
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
from PIL import Image

logger = logging.getLogger(__name__)


class PDFExtractor:
    """Extrait le texte d'un fichier PDF (natif ou scanné).

    Exemple d'utilisation ::

        from src.ocr import ImageExtractor, PDFExtractor

        img_ext = ImageExtractor()
        pdf_ext = PDFExtractor(ocr_fallback=img_ext)
        texte = pdf_ext.extract("data/raw/bulletin_salaire/doc1.pdf")
        print(texte[:200])
    """

    # Nombre minimum de caractères pour considérer qu'une page a du texte natif
    MIN_NATIVE_TEXT_LEN = 50

    def __init__(self, ocr_fallback=None):
        """
        Args:
            ocr_fallback: instance d'ImageExtractor utilisée quand la page
                          ne contient pas de texte natif (PDF scanné).
        """
        self.ocr_fallback = ocr_fallback

    def extract(self, pdf_path: "str | Path") -> str:
        """Extrait le texte complet d'un PDF.

        Args:
            pdf_path: chemin vers le fichier PDF.

        Returns:
            Texte brut concaténé de toutes les pages.

        Raises:
            FileNotFoundError: si le fichier est introuvable.
            RuntimeError: si PyMuPDF ne peut pas ouvrir le fichier.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF introuvable : {pdf_path}")

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as exc:
            raise RuntimeError(f"Impossible d'ouvrir le PDF {pdf_path}") from exc

        pages_text = []
        for page_num, page in enumerate(doc):
            text = page.get_text("text").strip()

            if len(text) >= self.MIN_NATIVE_TEXT_LEN:
                # Texte natif disponible — pas besoin d'OCR
                pages_text.append(text)

            elif self.ocr_fallback is not None:
                # Page scannée : rastérisation à 300 DPI puis OCR
                logger.info(
                    "PDF '%s' page %d : pas de texte natif, OCR en cours…",
                    pdf_path.name,
                    page_num + 1,
                )
                pix = page.get_pixmap(dpi=300)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = self.ocr_fallback.extract(img)
                pages_text.append(ocr_text)

            else:
                logger.warning(
                    "PDF '%s' page %d vide et aucun fallback OCR configuré.",
                    pdf_path.name,
                    page_num + 1,
                )

        doc.close()
        return "\n".join(pages_text)