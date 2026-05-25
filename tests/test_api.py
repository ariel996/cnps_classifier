"""
Tests unitaires — Étape 3 : API FastAPI
pytest tests/test_api.py -v
"""
import io
import json
import pickle
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------

@pytest.fixture
def mock_service():
    """Remplace ClassifierService par un mock pour les tests."""
    with patch("src.api.routes._get_service") as mock_get:
        svc = MagicMock()
        svc.model_loaded = True
        svc._model_type = "baseline"
        svc.predict.return_value = ("bulletin_salaire", 0.92, ["salaire", "brut"])
        svc.save_feedback.return_value = "abc12345"
        mock_get.return_value = svc
        yield svc


@pytest.fixture
def client(mock_service):
    """Client de test avec le mock service injecté."""
    # On doit aussi patcher le lifespan pour éviter le chargement réel du modèle
    with patch("src.api.main.ClassifierService.get_instance") as mock_inst:
        mock_inst.return_value = mock_service
        from src.api.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


@pytest.fixture
def client_no_model():
    """Client avec un service sans modèle chargé."""
    with patch("src.api.routes._get_service") as mock_get:
        svc = MagicMock()
        svc.model_loaded = False
        svc._model_type = "baseline"
        mock_get.return_value = svc
        with patch("src.api.main.ClassifierService.get_instance") as mock_inst:
            mock_inst.return_value = svc
            from src.api.main import app
            with TestClient(app, raise_server_exceptions=False) as c:
                yield c


def _make_pdf_bytes() -> bytes:
    """Crée un PDF minimaliste valide pour les tests."""
    return b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF"


def _make_image_bytes() -> bytes:
    """Crée une image PNG 1x1 pixel pour les tests."""
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


# -----------------------------------------------------------------------
# GET /health
# -----------------------------------------------------------------------

class TestHealth:

    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert "version" in data

    def test_health_no_model(self, client_no_model):
        resp = client_no_model.get("/health")
        assert resp.status_code == 200
        assert resp.json()["model_loaded"] is False


# -----------------------------------------------------------------------
# GET /classes
# -----------------------------------------------------------------------

class TestGetClasses:

    def test_returns_11_classes(self, client):
        resp = client.get("/classes")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 11
        assert "bulletin_salaire" in data["classes"]
        assert "autre" in data["classes"]

    def test_classes_list_not_empty(self, client):
        resp = client.get("/classes")
        assert len(resp.json()["classes"]) > 0


# -----------------------------------------------------------------------
# POST /classify
# -----------------------------------------------------------------------

class TestClassify:

    def test_classify_pdf(self, client, mock_service):
        resp = client.post(
            "/classify",
            files={"file": ("doc.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["label"] == "bulletin_salaire"
        assert 0.0 <= data["confidence"] <= 1.0
        assert data["filename"] == "doc.pdf"
        assert "keywords" in data

    def test_classify_image(self, client, mock_service):
        resp = client.post(
            "/classify",
            files={"file": ("scan.png", _make_image_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        assert resp.json()["label"] == "bulletin_salaire"

    def test_unsupported_format(self, client):
        resp = client.post(
            "/classify",
            files={"file": ("doc.docx", b"fake content", "application/octet-stream")},
        )
        assert resp.status_code == 415

    def test_no_model_returns_503(self, client_no_model):
        resp = client_no_model.post(
            "/classify",
            files={"file": ("doc.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        assert resp.status_code == 503

    def test_service_error_returns_400(self, client, mock_service):
        mock_service.predict.side_effect = ValueError("Texte trop court")
        resp = client.post(
            "/classify",
            files={"file": ("doc.pdf", _make_pdf_bytes(), "application/pdf")},
        )
        assert resp.status_code == 400


# -----------------------------------------------------------------------
# POST /classify/batch
# -----------------------------------------------------------------------

class TestClassifyBatch:

    def test_batch_multiple_files(self, client, mock_service):
        files = [
            ("files", ("doc1.pdf", _make_pdf_bytes(), "application/pdf")),
            ("files", ("doc2.png", _make_image_bytes(), "image/png")),
        ]
        resp = client.post("/classify/batch", files=files)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert data["success"] == 2
        assert data["errors"] == 0

    def test_batch_with_invalid_file(self, client, mock_service):
        files = [
            ("files", ("valid.pdf",  _make_pdf_bytes(),  "application/pdf")),
            ("files", ("bad.docx",   b"fake",             "application/octet-stream")),
        ]
        resp = client.post("/classify/batch", files=files)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert data["errors"] >= 1


# -----------------------------------------------------------------------
# POST /feedback
# -----------------------------------------------------------------------

class TestFeedback:

    def test_valid_feedback(self, client, mock_service):
        payload = {
            "filename": "doc.pdf",
            "predicted_label": "autre",
            "correct_label": "certificat_medical",
            "confidence": 0.45,
            "comment": "Le modèle a confondu avec 'autre'",
        }
        resp = client.post("/feedback", json=payload)
        assert resp.status_code == 201
        data = resp.json()
        assert data["stored"] is True
        assert "feedback_id" in data

    def test_invalid_correct_label(self, client):
        payload = {
            "filename": "doc.pdf",
            "predicted_label": "autre",
            "correct_label": "classe_inexistante",
        }
        resp = client.post("/feedback", json=payload)
        assert resp.status_code == 422

    def test_feedback_missing_field(self, client):
        resp = client.post("/feedback", json={"filename": "doc.pdf"})
        assert resp.status_code == 422