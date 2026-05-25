"""
Helpers d'affichage Streamlit :
- Aperçu PDF (première page → image)
- Aperçu image
- Badge couleur par classe
- Barre de confiance
"""
import base64
import io
from typing import Optional

import streamlit as st

# -----------------------------------------------------------------------
# Couleurs par classe de document
# -----------------------------------------------------------------------
CLASS_COLORS = {
    "acte_naissance":               "#4CAF50",   # vert
    "formulaire_pension_retraite":  "#2196F3",   # bleu
    "declaration_accident_travail": "#F44336",   # rouge
    "certificat_medical":           "#9C27B0",   # violet
    "fiche_immatriculation":        "#FF9800",   # orange
    "bulletin_salaire":             "#00BCD4",   # cyan
    "acte_mariage_deces":           "#795548",   # marron
    "demande_remboursement_soins":  "#E91E63",   # rose
    "attestation_travail":          "#607D8B",   # gris-bleu
    "formulaire_invalidite_deces":  "#FF5722",   # orange foncé
    "autre":                        "#9E9E9E",   # gris
}

CLASS_LABELS_FR = {
    "acte_naissance":               "Acte de naissance",
    "formulaire_pension_retraite":  "Formulaire pension / retraite",
    "declaration_accident_travail": "Déclaration accident de travail",
    "certificat_medical":           "Certificat médical",
    "fiche_immatriculation":        "Fiche d'immatriculation",
    "bulletin_salaire":             "Bulletin de salaire",
    "acte_mariage_deces":           "Acte de mariage / décès",
    "demande_remboursement_soins":  "Demande de remboursement de soins",
    "attestation_travail":          "Attestation de travail",
    "formulaire_invalidite_deces":  "Formulaire invalidité / décès",
    "autre":                        "Autre document",
}


def label_badge(label: str) -> str:
    """Retourne un badge HTML coloré pour une classe."""
    color = CLASS_COLORS.get(label, "#9E9E9E")
    text = CLASS_LABELS_FR.get(label, label)
    return (
        f'<span style="background-color:{color};color:white;'
        f'padding:4px 12px;border-radius:12px;font-weight:600;'
        f'font-size:0.9em;">{text}</span>'
    )


def confidence_bar(score: float) -> None:
    """Affiche une barre de progression colorée selon le score."""
    pct = int(score * 100)
    if pct >= 80:
        color = "#4CAF50"
        mention = "Haute confiance"
    elif pct >= 55:
        color = "#FF9800"
        mention = "Confiance modérée"
    else:
        color = "#F44336"
        mention = "Faible confiance — vérification recommandée"

    st.markdown(
        f"""
        <div style="margin:8px 0">
            <div style="display:flex;justify-content:space-between;
                        font-size:0.85em;color:#555;margin-bottom:4px">
                <span>{mention}</span><span><b>{pct}%</b></span>
            </div>
            <div style="background:#e0e0e0;border-radius:6px;height:14px">
                <div style="width:{pct}%;background:{color};
                            border-radius:6px;height:14px;
                            transition:width 0.4s ease"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def preview_document(file_bytes: bytes, filename: str) -> None:
    """Affiche un aperçu du document uploadé."""
    ext = filename.rsplit(".", 1)[-1].lower()

    if ext == "pdf":
        _preview_pdf(file_bytes)
    elif ext in ("png", "jpg", "jpeg", "bmp", "tiff", "tif"):
        from PIL import Image
        img = Image.open(io.BytesIO(file_bytes))
        st.image(img, caption=filename, use_container_width=True)
    else:
        st.info("Aperçu non disponible pour ce format.")


def _preview_pdf(pdf_bytes: bytes) -> None:
    """Rastérise la première page d'un PDF et l'affiche."""
    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = doc[0]
        pix = page.get_pixmap(dpi=120)
        img_bytes = pix.tobytes("png")
        doc.close()
        from PIL import Image
        img = Image.open(io.BytesIO(img_bytes))
        st.image(img, caption="Aperçu — page 1", use_container_width=True)
    except Exception:
        # Fallback : affichage dans un iframe base64
        b64 = base64.b64encode(pdf_bytes).decode()
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64}" '
            f'width="100%" height="500px"></iframe>',
            unsafe_allow_html=True,
        )


def api_status_badge(loaded: bool, model_type: str) -> None:
    """Affiche un indicateur de statut de l'API dans la sidebar."""
    if loaded:
        st.sidebar.success(f"API connectée · modèle **{model_type}**")
    else:
        st.sidebar.error("API non disponible ou modèle non chargé")