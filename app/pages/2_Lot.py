"""
Page 2 — Classification par lot.

Fonctionnalités :
- Upload de plusieurs fichiers simultanément
- Tableau des résultats en temps réel (barre de progression)
- Résumé : succès / erreurs / distribution des classes
- Export CSV des résultats
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import io
from datetime import datetime

import pandas as pd
import streamlit as st

from app.utils.api_client import classify_file
from app.utils.display import CLASS_LABELS_FR, CLASS_COLORS, label_badge

st.set_page_config(page_title="Lot · CNPS", page_icon="📦", layout="wide")

with st.sidebar:
    st.title("📦 Classification par lot")
    status = st.session_state.get("api_status", {})
    if status.get("loaded"):
        st.success(f"Modèle **{status.get('model_type', '—')}** chargé")
    else:
        st.warning("Modèle non disponible")

st.title("📦 Classification par lot")
st.caption("Traitez plusieurs documents en une seule fois et exportez les résultats.")

# -----------------------------------------------------------------------
# Upload multiple
# -----------------------------------------------------------------------
uploaded_files = st.file_uploader(
    "Sélectionnez plusieurs fichiers",
    type=["pdf", "png", "jpg", "jpeg", "tiff", "tif", "bmp"],
    accept_multiple_files=True,
    help="Vous pouvez sélectionner jusqu'à 50 fichiers",
)

if not uploaded_files:
    st.info("Aucun fichier sélectionné.")
    st.stop()

st.markdown(f"**{len(uploaded_files)} fichier(s) sélectionné(s)**")

if st.button("🚀 Lancer la classification", type="primary"):
    results   = []
    errors    = []
    progress  = st.progress(0, text="Classification en cours…")
    status_ph = st.empty()

    hist = st.session_state.get("history", [])

    for i, f in enumerate(uploaded_files):
        status_ph.markdown(f"⏳ Traitement : **{f.name}** ({i+1}/{len(uploaded_files)})")
        content = f.read()
        try:
            r = classify_file(content, f.name)
            entry = {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "filename":  f.name,
                "label":     r["label"],
                "label_fr":  CLASS_LABELS_FR.get(r["label"], r["label"]),
                "confidence":round(r["confidence"], 3),
                "keywords":  ", ".join(r.get("keywords", [])),
                "model":     r.get("model_used", "—"),
                "statut":    "✅ OK",
            }
            results.append(entry)
            hist.append({**entry, "keywords": r.get("keywords", [])})
        except Exception as exc:
            errors.append({"filename": f.name, "erreur": str(exc)})
            results.append({
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "filename":  f.name,
                "label":     "—",
                "label_fr":  "—",
                "confidence": 0.0,
                "keywords":  "",
                "model":     "—",
                "statut":    "❌ Erreur",
            })

        progress.progress((i + 1) / len(uploaded_files))

    st.session_state["history"] = hist
    progress.empty()
    status_ph.empty()

    # ---------------------------------------------------------------
    # Résumé
    # ---------------------------------------------------------------
    n_ok  = len([r for r in results if r["statut"] == "✅ OK"])
    n_err = len(errors)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total traités", len(results))
    col2.metric("Succès",        n_ok,  delta=None)
    col3.metric("Erreurs",       n_err, delta=None, delta_color="inverse" if n_err else "off")

    # ---------------------------------------------------------------
    # Tableau des résultats
    # ---------------------------------------------------------------
    df = pd.DataFrame(results)
    st.subheader("Résultats détaillés")
    st.dataframe(
        df[["filename", "label_fr", "confidence", "keywords", "statut"]].rename(columns={
            "filename":   "Fichier",
            "label_fr":   "Classe prédite",
            "confidence": "Confiance",
            "keywords":   "Mots-clés",
            "statut":     "Statut",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # ---------------------------------------------------------------
    # Distribution des classes (mini graphe)
    # ---------------------------------------------------------------
    ok_results = [r for r in results if r["label"] != "—"]
    if ok_results:
        st.subheader("Distribution des classes")
        dist = pd.Series([r["label_fr"] for r in ok_results]).value_counts()
        st.bar_chart(dist)

    # ---------------------------------------------------------------
    # Export CSV
    # ---------------------------------------------------------------
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False, encoding="utf-8")
    st.download_button(
        label="⬇️ Télécharger les résultats (CSV)",
        data=csv_buf.getvalue().encode("utf-8"),
        file_name=f"cnps_lot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )

    # Erreurs détaillées
    if errors:
        with st.expander(f"⚠️ Détail des erreurs ({n_err})"):
            for e in errors:
                st.error(f"**{e['filename']}** : {e['erreur']}")