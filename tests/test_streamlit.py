"""
Tests unitaires — Étape 4 : Interface Streamlit
(teste les utilitaires sans démarrer Streamlit)
pytest tests/test_streamlit.py -v
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from unittest.mock import patch, MagicMock


# -----------------------------------------------------------------------
# Tests display helpers (pas de dépendance Streamlit)
# -----------------------------------------------------------------------

class TestDisplayHelpers:

    def test_label_badge_known_class(self):
        from app.utils.display import label_badge
        html = label_badge("bulletin_salaire")
        assert "bulletin" in html.lower() or "salaire" in html.lower()
        assert "background-color" in html
        assert "#" in html  # couleur hex

    def test_label_badge_unknown_class(self):
        from app.utils.display import label_badge
        html = label_badge("classe_inconnue")
        assert "classe_inconnue" in html
        assert "#9E9E9E" in html  # couleur gris par défaut

    def test_all_classes_have_color(self):
        from app.utils.display import CLASS_COLORS, CLASS_LABELS_FR
        expected = [
            "acte_naissance", "formulaire_pension_retraite",
            "declaration_accident_travail", "certificat_medical",
            "fiche_immatriculation", "bulletin_salaire",
            "acte_mariage_deces", "demande_remboursement_soins",
            "attestation_travail", "formulaire_invalidite_deces", "autre",
        ]
        for cls in expected:
            assert cls in CLASS_COLORS, f"Couleur manquante pour '{cls}'"
            assert cls in CLASS_LABELS_FR, f"Label FR manquant pour '{cls}'"

    def test_class_labels_not_empty(self):
        from app.utils.display import CLASS_LABELS_FR
        for cls, label in CLASS_LABELS_FR.items():
            assert label.strip(), f"Label vide pour '{cls}'"


# -----------------------------------------------------------------------
# Tests api_client (avec mocks HTTP)
# -----------------------------------------------------------------------

class TestAPIClient:

    @patch("app.utils.api_client.requests.post")
    def test_classify_file_ok(self, mock_post):
        mock_post.return_value.json.return_value = {
            "filename": "doc.pdf",
            "label": "bulletin_salaire",
            "confidence": 0.92,
            "keywords": ["salaire"],
            "model_used": "baseline",
        }
        mock_post.return_value.raise_for_status = lambda: None

        from app.utils.api_client import classify_file
        result = classify_file(b"fake bytes", "doc.pdf")
        assert result["label"] == "bulletin_salaire"
        assert result["confidence"] == 0.92

    @patch("app.utils.api_client.requests.get")
    def test_health_ok(self, mock_get):
        mock_get.return_value.json.return_value = {
            "status": "ok", "model_loaded": True, "model_type": "baseline"
        }
        mock_get.return_value.raise_for_status = lambda: None

        from app.utils.api_client import health
        h = health()
        assert h["status"] == "ok"
        assert h["model_loaded"] is True

    @patch("app.utils.api_client.requests.get")
    def test_get_classes(self, mock_get):
        mock_get.return_value.json.return_value = {
            "classes": ["bulletin_salaire", "certificat_medical"],
            "total": 2,
        }
        mock_get.return_value.raise_for_status = lambda: None

        from app.utils.api_client import get_classes
        classes = get_classes()
        assert "bulletin_salaire" in classes

    @patch("app.utils.api_client.requests.post")
    def test_send_feedback_ok(self, mock_post):
        mock_post.return_value.json.return_value = {
            "message": "OK", "feedback_id": "abc123", "stored": True
        }
        mock_post.return_value.raise_for_status = lambda: None

        from app.utils.api_client import send_feedback
        resp = send_feedback("doc.pdf", "autre", "certificat_medical", 0.45)
        assert resp["stored"] is True
        assert resp["feedback_id"] == "abc123"

    @patch("app.utils.api_client.requests.post")
    def test_classify_raises_on_error(self, mock_post):
        import requests as req_lib
        mock_post.return_value.raise_for_status.side_effect = req_lib.HTTPError("500")

        from app.utils.api_client import classify_file
        with pytest.raises(req_lib.HTTPError):
            classify_file(b"bytes", "doc.pdf")