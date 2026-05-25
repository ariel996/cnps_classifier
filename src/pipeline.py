"""
Pipeline principal de construction du dataset CNPS.

Ce script :
1. Parcourt data/raw/<classe>/ pour chaque classe de document.
2. Extrait le texte de chaque fichier (PDF natif, PDF scanné, image).
3. Nettoie le texte avec TextCleaner.
4. Sauvegarde dataset_raw.csv (avant augmentation).
5. Équilibre les classes avec DataAugmentor.
6. Sauvegarde dataset.csv (prêt pour l'entraînement ML).
7. Génère stats.json avec la distribution des classes.

Usage ::

    python -m src.pipeline
    # ou avec des arguments :
    python -m src.pipeline --raw-dir data/raw --target 100

"""
import argparse
import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

from src.ocr.image_extractor import ImageExtractor
from src.ocr.pdf_extractor import PDFExtractor
from src.preprocessing.data_augmentor import DataAugmentor
from src.preprocessing.text_cleaner import TextCleaner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Classes de documents CNPS (ordre canonique)
# -----------------------------------------------------------------------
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

PDF_EXT   = {".pdf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
ALL_EXT   = PDF_EXT | IMAGE_EXT

# Longueur minimale d'un texte extrait pour être conservé
MIN_TEXT_LEN = 20


class DataPipeline:
    """Orchestre l'extraction, le nettoyage et l'augmentation des données.

    Exemple d'utilisation ::

        pipeline = DataPipeline(
            raw_dir="data/raw",
            processed_dir="data/processed",
            target_per_class=80,
            augment=True,
        )
        dataset_path = pipeline.run()
        print(f"Dataset prêt : {dataset_path}")
    """

    def __init__(
        self,
        raw_dir: "str | Path" = "data/raw",
        processed_dir: "str | Path" = "data/processed",
        target_per_class: int = 100,
        augment: bool = True,
        tesseract_cmd: Optional[str] = None,
    ):
        """
        Args:
            raw_dir: répertoire contenant un sous-dossier par classe.
            processed_dir: répertoire de sortie pour les CSVs.
            target_per_class: nombre minimum d'exemples par classe après augmentation.
            augment: active l'augmentation de données.
            tesseract_cmd: chemin vers tesseract.exe si non dans le PATH.
                           Exemple Windows : r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
        """
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.target_per_class = target_per_class
        self.do_augment = augment

        # Composants du pipeline
        self.image_extractor = ImageExtractor(
            use_easyocr=True,
            tesseract_cmd=tesseract_cmd,
        )
        self.pdf_extractor = PDFExtractor(ocr_fallback=self.image_extractor)
        self.cleaner = TextCleaner(remove_stopwords=False)
        self.augmentor = DataAugmentor()

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def _extract_text(self, filepath: Path) -> str:
        """Route l'extraction vers PDF ou image selon l'extension."""
        suffix = filepath.suffix.lower()
        if suffix in PDF_EXT:
            return self.pdf_extractor.extract(filepath)
        elif suffix in IMAGE_EXT:
            return self.image_extractor.extract(filepath)
        logger.warning("Extension non supportée : %s", filepath.name)
        return ""

    def _process_class(self, label: str) -> Tuple[List[str], List[str]]:
        """Extrait et nettoie les textes d'une classe.

        Returns:
            Tuple (textes, étiquettes) pour les fichiers valides.
        """
        class_dir = self.raw_dir / label
        if not class_dir.exists():
            logger.warning("Dossier absent : %s", class_dir)
            return [], []

        files = [f for f in class_dir.iterdir() if f.suffix.lower() in ALL_EXT]
        logger.info("Classe '%-35s' : %d fichier(s)", label, len(files))

        texts, labels = [], []
        for filepath in files:
            try:
                raw = self._extract_text(filepath)
                clean = self.cleaner.clean(raw)
                if len(clean) < MIN_TEXT_LEN:
                    logger.warning("  ✗ %s — texte trop court (%d car.), ignoré",
                                   filepath.name, len(clean))
                    continue
                texts.append(clean)
                labels.append(label)
                logger.debug("  ✓ %s — %d tokens", filepath.name, len(clean.split()))
            except Exception as exc:
                logger.error("  ✗ Erreur sur '%s' : %s", filepath.name, exc)

        return texts, labels

    # ------------------------------------------------------------------
    # Pipeline principal
    # ------------------------------------------------------------------

    def run(self) -> Path:
        """Lance le pipeline complet.

        Étapes :
        1. Extraction + nettoyage pour chaque classe.
        2. Sauvegarde de dataset_raw.csv.
        3. Augmentation de données (optionnelle).
        4. Sauvegarde de dataset.csv.
        5. Sauvegarde de stats.json.

        Returns:
            Chemin vers le fichier dataset.csv final.
        """
        logger.info("=" * 60)
        logger.info("PIPELINE CNPS — démarrage")
        logger.info("  raw_dir        : %s", self.raw_dir)
        logger.info("  processed_dir  : %s", self.processed_dir)
        logger.info("  target/classe  : %d", self.target_per_class)
        logger.info("  augmentation   : %s", self.do_augment)
        logger.info("=" * 60)

        all_texts: List[str] = []
        all_labels: List[str] = []

        for label in CLASSES:
            texts, labels = self._process_class(label)
            all_texts.extend(texts)
            all_labels.extend(labels)

        total_raw = len(all_texts)
        logger.info("─" * 60)
        logger.info("Extraction terminée : %d document(s) valides", total_raw)

        if total_raw == 0:
            logger.warning(
                "Aucun document trouvé dans '%s'.\n"
                "Placez vos fichiers dans data/raw/<nom_classe>/",
                self.raw_dir,
            )

        # Sauvegarde brute (avant augmentation)
        raw_csv = self.processed_dir / "dataset_raw.csv"
        _save_csv(all_texts, all_labels, raw_csv)
        logger.info("Dataset brut  → %s (%d exemples)", raw_csv, total_raw)

        # Augmentation
        if self.do_augment and total_raw > 0:
            all_texts, all_labels = self.augmentor.balance_dataset(
                all_texts, all_labels,
                target_per_class=self.target_per_class,
            )

        # Sauvegarde finale
        final_csv = self.processed_dir / "dataset.csv"
        _save_csv(all_texts, all_labels, final_csv)
        logger.info("Dataset final → %s (%d exemples)", final_csv, len(all_texts))

        # Statistiques
        stats_path = self.processed_dir / "stats.json"
        _save_stats(all_labels, stats_path)

        logger.info("=" * 60)
        logger.info("PIPELINE TERMINÉ")
        logger.info("=" * 60)
        return final_csv


# -----------------------------------------------------------------------
# Fonctions utilitaires
# -----------------------------------------------------------------------

def _save_csv(texts: List[str], labels: List[str], path: Path) -> None:
    """Sauvegarde les textes et étiquettes dans un CSV UTF-8."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(zip(texts, labels))


def _save_stats(labels: List[str], path: Path) -> None:
    """Sauvegarde la distribution des classes au format JSON."""
    distribution = dict(Counter(labels))
    stats = {
        "total": len(labels),
        "n_classes": len(distribution),
        "distribution": distribution,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info("Statistiques   → %s", path)


# -----------------------------------------------------------------------
# Point d'entrée CLI
# -----------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline de construction du dataset CNPS"
    )
    parser.add_argument(
        "--raw-dir", default="data/raw",
        help="Répertoire des documents bruts (défaut: data/raw)"
    )
    parser.add_argument(
        "--processed-dir", default="data/processed",
        help="Répertoire de sortie (défaut: data/processed)"
    )
    parser.add_argument(
        "--target", type=int, default=100,
        help="Nombre minimum d'exemples par classe après augmentation (défaut: 100)"
    )
    parser.add_argument(
        "--no-augment", action="store_true",
        help="Désactive l'augmentation de données"
    )
    parser.add_argument(
        "--tesseract-cmd", default=None,
        help="Chemin vers tesseract.exe (Windows)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    pipeline = DataPipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        target_per_class=args.target,
        augment=not args.no_augment,
        tesseract_cmd=args.tesseract_cmd,
    )
    pipeline.run()