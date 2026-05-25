"""
Script d'entraînement principal — Étape 2.

Lance le baseline (TF-IDF + SVM/LR) et/ou le fine-tuning transformer
sur le dataset produit par le pipeline étape 1.

Usage ::

    # Baseline uniquement (rapide)
    python -m src.models.train --model baseline --dataset data/processed/dataset.csv

    # Transformer (nécessite GPU recommandé)
    python -m src.models.train --model transformer --model-name xlm-roberta

    # Les deux avec comparaison
    python -m src.models.train --model all
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.models.baseline import BaselineClassifier
from src.models.evaluator import ModelEvaluator
from src.models.transformer_model import TransformerClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_dataset(csv_path: str) -> tuple:
    """Charge le dataset CSV et retourne (texts, labels)."""
    df = pd.read_csv(csv_path, encoding="utf-8")
    if "text" not in df.columns or "label" not in df.columns:
        logger.error("Le CSV doit contenir les colonnes 'text' et 'label'.")
        sys.exit(1)
    # Supprime les lignes vides
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip().str.len() > 10]
    logger.info("Dataset chargé : %d exemples | %d classes", len(df), df["label"].nunique())
    return df["text"].tolist(), df["label"].tolist()


def run_baseline(texts, labels, model_type: str, save_dir: str) -> dict:
    """Entraîne et évalue le modèle baseline."""
    clf = BaselineClassifier(model_type=model_type)
    results = clf.train_evaluate(texts, labels)
    save_path = Path(save_dir) / f"baseline_{model_type}.pkl"
    clf.save(save_path)

    # Interprétabilité (LR uniquement)
    if model_type == "lr":
        logger.info("Top features par classe (LogisticRegression) :")
        classes_sample = ["bulletin_salaire", "certificat_medical", "acte_naissance"]
        for cls in classes_sample:
            features = clf.top_features(cls, n=10)
            if features:
                logger.info(
                    "  %s → %s",
                    cls,
                    ", ".join(f"{w}({s:.2f})" for w, s in features),
                )
    return results


def run_transformer(texts, labels, model_name: str, save_dir: str) -> dict:
    """Fine-tune et évalue le modèle transformer."""
    clf = TransformerClassifier(
        model_name=model_name,
        save_dir=Path(save_dir) / f"transformer_{model_name.replace('/', '_')}",
    )
    return clf.train_evaluate(texts, labels)


def main():
    parser = argparse.ArgumentParser(description="Entraînement des modèles CNPS")
    parser.add_argument(
        "--model", choices=["baseline", "transformer", "all"], default="baseline",
        help="Modèle à entraîner"
    )
    parser.add_argument(
        "--baseline-type", choices=["svm", "lr"], default="svm",
        help="Type de modèle baseline"
    )
    parser.add_argument(
        "--model-name", default="xlm-roberta",
        choices=list(TransformerClassifier.__init__.__code__.co_varnames),
        help="Nom du modèle transformer (camembert ou xlm-roberta)"
    )
    parser.add_argument(
        "--dataset", default="data/processed/dataset.csv",
        help="Chemin vers le dataset CSV"
    )
    parser.add_argument(
        "--save-dir", default="models",
        help="Répertoire de sauvegarde des modèles"
    )
    args = parser.parse_args()

    texts, labels = load_dataset(args.dataset)
    evaluator = ModelEvaluator(output_dir=Path(args.save_dir) / "evaluation")

    # ------------------------------------------------------------------ Baseline
    if args.model in ("baseline", "all"):
        logger.info("─── BASELINE (%s) ───", args.baseline_type.upper())
        results = run_baseline(texts, labels, args.baseline_type, args.save_dir)
        logger.info("Résultats baseline : %s", {
            k: v for k, v in results.items() if k != "classification_report"
        })

    # ------------------------------------------------------------------ Transformer
    if args.model in ("transformer", "all"):
        logger.info("─── TRANSFORMER (%s) ───", args.model_name)
        results = run_transformer(texts, labels, args.model_name, args.save_dir)
        logger.info("Résultats transformer : %s", results)

    logger.info("Entraînement terminé. Modèles sauvegardés dans '%s'.", args.save_dir)


if __name__ == "__main__":
    main()