"""
Client HTTP pour l'API FastAPI CNPS.
Utilisé par toutes les pages Streamlit.
"""
import os
import requests
from typing import Optional

API_BASE = os.getenv("CNPS_API_URL", "http://localhost:8000")
TIMEOUT = 60  # secondes


def classify_file(file_bytes: bytes, filename: str) -> dict:
    """Envoie un fichier à POST /classify et retourne le JSON de réponse."""
    resp = requests.post(
        f"{API_BASE}/classify",
        files={"file": (filename, file_bytes, _mime(filename))},
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def classify_batch(files: list[tuple]) -> dict:
    """Envoie plusieurs fichiers à POST /classify/batch.
    files : liste de (filename, bytes)
    """
    multi = [("files", (name, data, _mime(name))) for name, data in files]
    resp = requests.post(
        f"{API_BASE}/classify/batch",
        files=multi,
        timeout=TIMEOUT * 3,
    )
    resp.raise_for_status()
    return resp.json()


def get_classes() -> list[str]:
    resp = requests.get(f"{API_BASE}/classes", timeout=10)
    resp.raise_for_status()
    return resp.json()["classes"]


def health() -> dict:
    resp = requests.get(f"{API_BASE}/health", timeout=5)
    resp.raise_for_status()
    return resp.json()


def send_feedback(
    filename: str,
    predicted_label: str,
    correct_label: str,
    confidence: Optional[float] = None,
    comment: Optional[str] = None,
) -> dict:
    payload = {
        "filename": filename,
        "predicted_label": predicted_label,
        "correct_label": correct_label,
        "confidence": confidence,
        "comment": comment,
    }
    resp = requests.post(f"{API_BASE}/feedback", json=payload, timeout=10)
    resp.raise_for_status()
    return resp.json()


def _mime(filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower()
    return {
        "pdf":  "application/pdf",
        "png":  "image/png",
        "jpg":  "image/jpeg",
        "jpeg": "image/jpeg",
        "tiff": "image/tiff",
        "tif":  "image/tiff",
        "bmp":  "image/bmp",
    }.get(ext, "application/octet-stream")