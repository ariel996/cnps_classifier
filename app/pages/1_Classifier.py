"""
Page 1 — Classifier un document.

Fonctionnalités :
- Upload drag-and-drop (PDF ou image)
- Aperçu du document
- Résultat : classe prédite + barre de confiance + mots-clés
- Formulaire de correction (feedback vers l'API)
- Ajout automatique à l'historique de session
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from datetime import datetime
import streamlit as st
from app.utils.api_client import classify_file, get_classes, send_feedback
from app.utils.display import (
    CLASS_LABELS_FR,
    confidence_bar,
    label_badge,
    preview_document,
)

st.set_page_config(page_title="Classifier · CNPS", page_icon="📄", layout="wide")

# -----------------------------------------------------------------------
# Sidebar — statut API
# -----------------------------------------------------------------------
status = st.session_state.get("api_status", {})
with st.sidebar:
    st.title("📄 Classifier")
    if status.get("loaded"):
        st.success(f"Modèle **{status.get('model_type', '—')}** chargé")
    else:
        st.warning("Modèle non disponible")

# -----------------------------------------------------------------------
# Titre
# -----------------------------------------------------------------------
st.title("📄 Classifier un document")
st.caption("Uploadez un fichier PDF ou image pour obtenir sa classification automatique.")

# -----------------------------------------------------------------------
# Zone d'upload
# -----------------------------------------------------------------------
uploaded = st.file_uploader(
    "Glissez-déposez votre document ici",
    type=["pdf", "png", "jpg", "jpeg", "tiff", "tif", "bmp"],
    help="Formats acceptés : PDF, PNG, JPG, TIFF, BMP — taille max 20 Mo",
)

if uploaded is None:
    st.info("Aucun fichier sélectionné. Uploadez un document pour démarrer.")
    st.stop()

file_bytes = uploaded.read()
filename   = uploaded.name

# -----------------------------------------------------------------------
# Mise en page : aperçu à gauche, résultat à droite
# -----------------------------------------------------------------------
col_preview, col_result = st.columns([1, 1], gap="large")

with col_preview:
    st.subheader("Aperçu du document")
    preview_document(file_bytes, filename)

with col_result:
    st.subheader("Résultat de la classification")

    with st.spinner("Classification en cours…"):
        try:
            result = classify_file(file_bytes, filename)
            error  = None
        except Exception as exc:
            result = None
            error  = str(exc)

    if error:
        st.error(f"Erreur lors de la classification : {error}")
        st.stop()

    label      = result["label"]
    confidence = result["confidence"]
    keywords   = result.get("keywords", [])
    model_used = result.get("model_used", "—")

    # Badge classe
    st.markdown(label_badge(label), unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # Barre de confiance
    confidence_bar(confidence)

    # Mots-clés détectés
    if keywords:
        st.markdown("**Mots-clés détectés :**")
        st.markdown(
            " ".join(
                f'<span style="background:#e3f2fd;color:#1565c0;'
                f'padding:2px 8px;border-radius:10px;margin:2px;'
                f'font-size:0.85em">{kw}</span>'
                for kw in keywords
            ),
            unsafe_allow_html=True,
        )

    st.caption(f"Modèle : `{model_used}` · Fichier : `{filename}`")

    # Ajout à l'historique
    history_entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "filename":  filename,
        "label":     label,
        "label_fr":  CLASS_LABELS_FR.get(label, label),
        "confidence": confidence,
        "keywords":  keywords,
        "model":     model_used,
    }
    # Éviter les doublons consécutifs
    hist = st.session_state.get("history", [])
    if not hist or hist[-1]["filename"] != filename:
        hist.append(history_entry)
        st.session_state["history"] = hist

    # ---------------------------------------------------------------
    # Formulaire de feedback
    # ---------------------------------------------------------------
    st.divider()
    with st.expander("✏️ Corriger cette prédiction"):
        st.caption(
            "Si la classification est incorrecte, sélectionnez la bonne classe. "
            "Votre correction sera enregistrée pour améliorer le modèle."
        )
        try:
            classes = get_classes()
        except Exception:
            classes = list(CLASS_LABELS_FR.keys())

        correct = st.selectbox(
            "Classe correcte",
            options=classes,
            format_func=lambda c: CLASS_LABELS_FR.get(c, c),
            index=classes.index(label) if label in classes else 0,
        )
        comment = st.text_area("Commentaire (optionnel)", max_chars=300)

        if st.button("Envoyer la correction", type="primary"):
            try:
                resp = send_feedback(
                    filename=filename,
                    predicted_label=label,
                    correct_label=correct,
                    confidence=confidence,
                    comment=comment or None,
                )
                st.success(f"Merci ! Feedback enregistré (ID : `{resp['feedback_id']}`).")
            except Exception as exc:
                st.error(f"Impossible d'enregistrer le feedback : {exc}")