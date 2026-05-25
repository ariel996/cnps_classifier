"""
Tests unitaires — Étape 2 : Modèles ML/NLP
pytest tests/test_models.py -v
"""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch


# -----------------------------------------------------------------------
# BaselineClassifier
# -----------------------------------------------------------------------

class TestBaselineClassifier:
    """Tests du classifieur TF-IDF + SVM/LR."""

    # Données synthétiques minimalistes
    TEXTS = [
        "bulletin de salaire brut net cotisation employeur",
        "salaire rémunération paie employé prime retenue",
        "certificat médical docteur diagnostic maladie",
        "médecin traitement ordonnance pathologie soin",
        "attestation travail contrat employeur poste certifie",
        "emploi période exercé fonction convention attestation",
        "accident blessure lésion sinistre chantier déclaration",
        "victime employeur sinistre déclaration accident travail",
    ] * 5  # répétition pour avoir assez d'exemples par classe

    LABELS = (
        ["bulletin_salaire"] * 2 + ["certificat_medical"] * 2 +
        ["attestation_travail"] * 2 + ["declaration_accident_travail"] * 2
    ) * 5

    def test_svm_train_predict(self):
        from src.models.baseline import BaselineClassifier
        clf = BaselineClassifier(model_type="svm", cv_folds=2)
        results = clf.train_evaluate(self.TEXTS, self.LABELS, test_size=0.25)
        assert "test_accuracy" in results
        assert 0.0 <= results["test_accuracy"] <= 1.0
        assert "cv_f1_macro_mean" in results

    def test_lr_train_predict(self):
        from src.models.baseline import BaselineClassifier
        clf = BaselineClassifier(model_type="lr", cv_folds=2)
        results = clf.train_evaluate(self.TEXTS, self.LABELS, test_size=0.25)
        assert "test_f1_weighted" in results

    def test_predict_returns_label_and_score(self):
        from src.models.baseline import BaselineClassifier
        clf = BaselineClassifier(model_type="svm", cv_folds=2)
        clf.train_evaluate(self.TEXTS, self.LABELS, test_size=0.25)
        label, score = clf.predict("salaire brut net cotisation")
        assert isinstance(label, str)
        assert 0.0 <= score <= 1.0

    def test_predict_batch(self):
        from src.models.baseline import BaselineClassifier
        clf = BaselineClassifier(model_type="svm", cv_folds=2)
        clf.train_evaluate(self.TEXTS, self.LABELS, test_size=0.25)
        results = clf.predict_batch(["salaire", "médecin certificat"])
        assert len(results) == 2
        for label, score in results:
            assert isinstance(label, str)
            assert 0.0 <= score <= 1.0

    def test_top_features_lr_only(self):
        from src.models.baseline import BaselineClassifier
        clf_lr  = BaselineClassifier(model_type="lr", cv_folds=2)
        clf_svm = BaselineClassifier(model_type="svm", cv_folds=2)
        clf_lr.train_evaluate(self.TEXTS, self.LABELS, test_size=0.25)
        clf_svm.train_evaluate(self.TEXTS, self.LABELS, test_size=0.25)
        features = clf_lr.top_features("bulletin_salaire", n=5)
        assert isinstance(features, list)
        # SVM → liste vide
        assert clf_svm.top_features("bulletin_salaire") == []

    def test_predict_before_train_raises(self):
        from src.models.baseline import BaselineClassifier
        clf = BaselineClassifier()
        with pytest.raises(RuntimeError):
            clf.predict("test")

    def test_invalid_model_type(self):
        from src.models.baseline import BaselineClassifier
        with pytest.raises(ValueError):
            BaselineClassifier(model_type="random_forest")

    def test_save_load(self, tmp_path):
        from src.models.baseline import BaselineClassifier
        clf = BaselineClassifier(model_type="lr", cv_folds=2)
        clf.train_evaluate(self.TEXTS, self.LABELS, test_size=0.25)
        path = tmp_path / "baseline_lr.pkl"
        clf.save(path)
        loaded = BaselineClassifier.load(path)
        label, score = loaded.predict("salaire brut net")
        assert isinstance(label, str)
        assert 0.0 <= score <= 1.0


# -----------------------------------------------------------------------
# ModelEvaluator
# -----------------------------------------------------------------------

class TestModelEvaluator:

    def test_add_results_and_compare(self, tmp_path):
        from src.models.evaluator import ModelEvaluator
        evaluator = ModelEvaluator(output_dir=tmp_path)
        y_true = ["a", "b", "a", "b", "a"]
        y_pred = ["a", "b", "b", "b", "a"]
        evaluator.add_results("svm", y_true, y_pred)
        evaluator.add_results("lr",  y_true, y_true)  # parfait
        evaluator.compare()
        assert (tmp_path / "comparison.csv").exists()
        assert (tmp_path / "report_svm.txt").exists()

    def test_plot_confusion_matrix(self, tmp_path):
        pytest.importorskip("matplotlib")
        pytest.importorskip("seaborn")
        from src.models.evaluator import ModelEvaluator
        evaluator = ModelEvaluator(output_dir=tmp_path)
        y = ["a", "b", "a", "b"]
        evaluator.add_results("svm", y, y)
        result = evaluator.plot_confusion_matrix("svm", class_names=["a", "b"])
        assert result is not None
        assert result.exists()