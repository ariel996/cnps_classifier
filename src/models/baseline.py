"""
Modèle baseline : TF-IDF + SVM (LinearSVC) ou LogisticRegression.

Avantages :
- Entraînement rapide (quelques secondes)
- Interprétable (coefficients par classe)
- Bon point de comparaison pour CamemBERT

Gestion du déséquilibre de classes :
- class_weight="balanced" (pondère automatiquement les classes rares)
- SMOTE textuel via DataAugmentor (étape 1) recommandé en amont

Évaluation :
- Validation croisée stratifiée (5 folds)
- Accuracy, F1-macro, F1-weighted, matrice de confusion
"""
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.features.vectorizer import TFIDFVectorizer

logger = logging.getLogger(__name__)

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


class BaselineClassifier:
    """Classifieur TF-IDF + SVM (ou LR) pour la classification CNPS.

    Exemple d'utilisation ::

        import pandas as pd
        from src.models.baseline import BaselineClassifier

        df = pd.read_csv("data/processed/dataset.csv")
        clf = BaselineClassifier(model_type="svm")
        results = clf.train_evaluate(df["text"].tolist(), df["label"].tolist())
        clf.save("models/baseline_svm.pkl")

        # Prédiction
        label, score = clf.predict("le salarié a déclaré un accident de travail")
        print(label, score)  # declaration_accident_travail  0.87
    """

    def __init__(
        self,
        model_type: str = "svm",
        cv_folds: int = 5,
        random_state: int = 42,
    ):
        """
        Args:
            model_type: "svm" (LinearSVC calibré) ou "lr" (LogisticRegression).
            cv_folds: nombre de folds pour la validation croisée.
            random_state: graine aléatoire pour la reproductibilité.
        """
        if model_type not in ("svm", "lr"):
            raise ValueError("model_type doit être 'svm' ou 'lr'")
        self.model_type = model_type
        self.cv_folds = cv_folds
        self.random_state = random_state

        self.vectorizer = TFIDFVectorizer()
        self._pipeline: Optional[Pipeline] = None

    # ------------------------------------------------------------------
    # Construction du pipeline sklearn
    # ------------------------------------------------------------------

    def _build_pipeline(self) -> Pipeline:
        """Crée le pipeline TF-IDF → classifieur."""
        if self.model_type == "svm":
            # LinearSVC est rapide mais ne donne pas de probabilités nativement.
            # CalibratedClassifierCV ajoute predict_proba via isotonic regression.
            base_clf = LinearSVC(
                C=1.0,
                class_weight="balanced",  # gère le déséquilibre automatiquement
                max_iter=2000,
                random_state=self.random_state,
            )
            classifier = CalibratedClassifierCV(base_clf, cv=3)
        else:
            classifier = LogisticRegression(
                C=5.0,
                class_weight="balanced",
                max_iter=1000,
                solver="saga",          # efficace pour grands vocabulaires
                multi_class="multinomial",
                random_state=self.random_state,
                n_jobs=-1,
            )

        return Pipeline([
            ("tfidf", self.vectorizer.sklearn_vectorizer),
            ("clf",   classifier),
        ])

    # ------------------------------------------------------------------
    # Entraînement + évaluation
    # ------------------------------------------------------------------

    def train_evaluate(
        self,
        texts: List[str],
        labels: List[str],
        test_size: float = 0.2,
    ) -> Dict:
        """Entraîne le modèle et évalue par validation croisée + split final.

        Étapes :
        1. Validation croisée stratifiée (cv_folds folds) → métriques robustes.
        2. Entraînement sur 80% / évaluation sur 20%.
        3. Rapport complet (accuracy, F1-macro, F1-weighted, conf. matrix).

        Args:
            texts: textes nettoyés.
            labels: étiquettes correspondantes.
            test_size: proportion du jeu de test pour l'évaluation finale.

        Returns:
            Dictionnaire de métriques.
        """
        from sklearn.model_selection import train_test_split

        logger.info("=" * 55)
        logger.info("BASELINE %s — entraînement", self.model_type.upper())
        logger.info("  Documents : %d | Classes : %d", len(texts), len(set(labels)))
        logger.info("=" * 55)

        # Construction du pipeline
        self._pipeline = self._build_pipeline()

        # ------ Validation croisée ------
        logger.info("Validation croisée (%d folds)…", self.cv_folds)
        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        cv_results = cross_validate(
            self._pipeline,
            texts, labels,
            cv=cv,
            scoring=["accuracy", "f1_macro", "f1_weighted"],
            n_jobs=-1,
        )

        cv_metrics = {
            "cv_accuracy_mean":   float(np.mean(cv_results["test_accuracy"])),
            "cv_accuracy_std":    float(np.std(cv_results["test_accuracy"])),
            "cv_f1_macro_mean":   float(np.mean(cv_results["test_f1_macro"])),
            "cv_f1_macro_std":    float(np.std(cv_results["test_f1_macro"])),
            "cv_f1_weighted_mean":float(np.mean(cv_results["test_f1_weighted"])),
            "cv_f1_weighted_std": float(np.std(cv_results["test_f1_weighted"])),
        }

        logger.info(
            "CV Accuracy  : %.4f ± %.4f",
            cv_metrics["cv_accuracy_mean"], cv_metrics["cv_accuracy_std"]
        )
        logger.info(
            "CV F1-macro  : %.4f ± %.4f",
            cv_metrics["cv_f1_macro_mean"], cv_metrics["cv_f1_macro_std"]
        )
        logger.info(
            "CV F1-weighted: %.4f ± %.4f",
            cv_metrics["cv_f1_weighted_mean"], cv_metrics["cv_f1_weighted_std"]
        )

        # ------ Split train/test final ------
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels,
            test_size=test_size,
            stratify=labels,
            random_state=self.random_state,
        )

        logger.info("Entraînement final sur %d documents…", len(X_train))
        self._pipeline.fit(X_train, y_train)

        y_pred = self._pipeline.predict(X_test)
        final_metrics = {
            "test_accuracy":   float(accuracy_score(y_test, y_pred)),
            "test_f1_macro":   float(f1_score(y_test, y_pred, average="macro",   zero_division=0)),
            "test_f1_weighted":float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        }

        logger.info("─" * 55)
        logger.info("Résultats sur le jeu de test (%d docs) :", len(X_test))
        logger.info("  Accuracy    : %.4f", final_metrics["test_accuracy"])
        logger.info("  F1-macro    : %.4f", final_metrics["test_f1_macro"])
        logger.info("  F1-weighted : %.4f", final_metrics["test_f1_weighted"])
        logger.info("─" * 55)

        # Rapport par classe
        report = classification_report(
            y_test, y_pred,
            target_names=sorted(set(labels)),
            zero_division=0,
        )
        logger.info("Rapport de classification :\n%s", report)

        # Matrice de confusion
        cm = confusion_matrix(y_test, y_pred, labels=sorted(set(labels)))
        logger.info("Matrice de confusion :\n%s", cm)

        return {**cv_metrics, **final_metrics, "classification_report": report}

    # ------------------------------------------------------------------
    # Inférence
    # ------------------------------------------------------------------

    def predict(self, text: str) -> Tuple[str, float]:
        """Prédit la classe d'un texte et retourne le score de confiance.

        Args:
            text: texte nettoyé (après TextCleaner).

        Returns:
            Tuple (label_prédit, score_de_confiance) entre 0 et 1.
        """
        if self._pipeline is None:
            raise RuntimeError("Le modèle n'est pas entraîné. Appelez train_evaluate() d'abord.")
        proba = self._pipeline.predict_proba([text])[0]
        idx = int(np.argmax(proba))
        classes = self._pipeline.classes_
        return str(classes[idx]), float(proba[idx])

    def predict_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        """Prédit pour une liste de textes."""
        if self._pipeline is None:
            raise RuntimeError("Modèle non entraîné.")
        probas = self._pipeline.predict_proba(texts)
        results = []
        classes = self._pipeline.classes_
        for proba in probas:
            idx = int(np.argmax(proba))
            results.append((str(classes[idx]), float(proba[idx])))
        return results

    # ------------------------------------------------------------------
    # Interprétabilité
    # ------------------------------------------------------------------

    def top_features(self, label: str, n: int = 15) -> List[Tuple[str, float]]:
        """Retourne les n termes TF-IDF les plus discriminants pour une classe.

        Fonctionne uniquement avec LogisticRegression.
        """
        if self.model_type != "lr":
            logger.warning("top_features() n'est disponible qu'avec model_type='lr'")
            return []
        clf = self._pipeline.named_steps["clf"]
        vec = self._pipeline.named_steps["tfidf"]
        feature_names = np.array(vec.get_feature_names_out())
        classes = list(clf.classes_)
        if label not in classes:
            return []
        idx = classes.index(label)
        coefs = clf.coef_[idx]
        top_idx = np.argsort(coefs)[::-1][:n]
        return [(feature_names[i], float(coefs[i])) for i in top_idx]

    # ------------------------------------------------------------------
    # Sauvegarde / chargement
    # ------------------------------------------------------------------

    def save(self, path: "str | Path") -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._pipeline, f)
        logger.info("Modèle baseline sauvegardé → %s", path)

    @classmethod
    def load(cls, path: "str | Path") -> "BaselineClassifier":
        path = Path(path)
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        instance = cls.__new__(cls)
        instance._pipeline = pipeline
        logger.info("Modèle baseline chargé ← %s", path)
        return instance