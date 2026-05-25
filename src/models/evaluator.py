"""
Évaluation comparative des modèles (baseline vs transformer).

Génère :
- Rapport texte par classe (precision, recall, F1, support)
- Matrice de confusion (texte ou PNG si matplotlib disponible)
- Comparaison résumée des modèles dans un CSV
"""
import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Évalue et compare plusieurs modèles sur le même jeu de test.

    Exemple d'utilisation ::

        evaluator = ModelEvaluator(output_dir="models/evaluation")

        # Après avoir obtenu les prédictions de chaque modèle :
        evaluator.add_results("svm",     y_true, y_pred_svm)
        evaluator.add_results("xlm_rob", y_true, y_pred_xlm)
        evaluator.compare()   # affiche et sauvegarde le tableau comparatif
        evaluator.plot_confusion_matrix("svm", class_names)
    """

    def __init__(self, output_dir: "str | Path" = "models/evaluation"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._results: Dict[str, Dict] = {}

    # ------------------------------------------------------------------

    def add_results(
        self,
        model_name: str,
        y_true: List[str],
        y_pred: List[str],
    ) -> Dict:
        """Calcule et stocke les métriques pour un modèle.

        Args:
            model_name: identifiant du modèle (ex. "svm", "xlm-roberta").
            y_true: étiquettes réelles.
            y_pred: étiquettes prédites.

        Returns:
            Dictionnaire de métriques.
        """
        from sklearn.metrics import accuracy_score, f1_score

        metrics = {
            "accuracy":    float(accuracy_score(y_true, y_pred)),
            "f1_macro":    float(f1_score(y_true, y_pred, average="macro",   zero_division=0)),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "report":      classification_report(y_true, y_pred, zero_division=0),
            "y_true":      list(y_true),
            "y_pred":      list(y_pred),
        }
        self._results[model_name] = metrics

        logger.info(
            "[%s] acc=%.4f | F1-macro=%.4f | F1-weighted=%.4f",
            model_name, metrics["accuracy"], metrics["f1_macro"], metrics["f1_weighted"],
        )
        # Sauvegarde du rapport par classe
        report_path = self.output_dir / f"report_{model_name}.txt"
        report_path.write_text(metrics["report"], encoding="utf-8")
        return metrics

    def compare(self) -> None:
        """Affiche et sauvegarde un tableau comparatif des modèles."""
        if not self._results:
            logger.warning("Aucun résultat enregistré.")
            return

        rows = []
        for name, m in self._results.items():
            rows.append({
                "model":        name,
                "accuracy":     f"{m['accuracy']:.4f}",
                "f1_macro":     f"{m['f1_macro']:.4f}",
                "f1_weighted":  f"{m['f1_weighted']:.4f}",
            })

        # Affichage console
        header = f"{'Modèle':<20} {'Accuracy':>10} {'F1-macro':>10} {'F1-weighted':>12}"
        logger.info("=" * len(header))
        logger.info("COMPARAISON DES MODÈLES")
        logger.info(header)
        logger.info("-" * len(header))
        for r in rows:
            logger.info(
                "%-20s %10s %10s %12s",
                r["model"], r["accuracy"], r["f1_macro"], r["f1_weighted"],
            )
        logger.info("=" * len(header))

        # Sauvegarde CSV
        csv_path = self.output_dir / "comparison.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["model", "accuracy", "f1_macro", "f1_weighted"])
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Comparaison sauvegardée → %s", csv_path)

    def plot_confusion_matrix(
        self,
        model_name: str,
        class_names: Optional[List[str]] = None,
        figsize: tuple = (12, 10),
    ) -> Optional[Path]:
        """Génère et sauvegarde la matrice de confusion (PNG).

        Requiert matplotlib et seaborn.

        Returns:
            Chemin vers le PNG généré, ou None si matplotlib n'est pas installé.
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            logger.warning("matplotlib/seaborn non installés — matrice non générée.")
            return None

        if model_name not in self._results:
            logger.error("Modèle '%s' non trouvé dans les résultats.", model_name)
            return None

        y_true = self._results[model_name]["y_true"]
        y_pred = self._results[model_name]["y_pred"]

        labels = class_names or sorted(set(y_true))
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        # Normalisation par ligne (recall par classe)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            cm_norm,
            annot=cm,           # affiche les comptages bruts dans les cellules
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            linewidths=0.5,
        )
        ax.set_xlabel("Prédit", fontsize=11)
        ax.set_ylabel("Réel", fontsize=11)
        ax.set_title(f"Matrice de confusion — {model_name}", fontsize=13)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        png_path = self.output_dir / f"confusion_{model_name}.png"
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        logger.info("Matrice de confusion → %s", png_path)
        return png_path