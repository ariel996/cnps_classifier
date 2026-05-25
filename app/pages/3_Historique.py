"""
Page 3 — Historique des classifications.

Fonctionnalités :
- Tableau de toutes les classifications de la session
- Filtres par classe et niveau de confiance
- Recherche par nom de fichier
- Export CSV de l'historique filtré
- Bouton de réinitialisation
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import io
from datetime import datetime

import pandas as pd
import streamlit as st

from app.utils.display import CLASS_LABELS_FR, label_badge

st.set_page_config(page_title="Historique · CNPS", page_icon="📋", layout="wide")

with st.sidebar:
    st.title("📋 Historique")
    if st.button("🗑️ Vider l'historique"):
        st.session_state["history"] = []
        st.rerun()

st.title("📋 Historique des classifications")

hist = st.session_state.get("history", [])

if not hist:
    st.info("Aucune classification enregistrée dans cette session. Commencez par classifier un document.")
    st.stop()

df = pd.DataFrame(hist)
df["confidence_pct"] = (df["confidence"] * 100).round(1).astype(str) + " %"

# -----------------------------------------------------------------------
# Filtres
# -----------------------------------------------------------------------
st.subheader("Filtres")
fcol1, fcol2, fcol3 = st.columns(3)

with fcol1:
    all_classes = sorted(df["label"].unique().tolist())
    selected_classes = st.multiselect(
        "Classe",
        options=all_classes,
        format_func=lambda c: CLASS_LABELS_FR.get(c, c),
        default=all_classes,
    )

with fcol2:
    min_conf = st.slider("Confiance minimale", 0, 100, 0, step=5, format="%d%%")

with fcol3:
    search = st.text_input("Rechercher un fichier", placeholder="nom du fichier…")

# Application des filtres
mask = (
    df["label"].isin(selected_classes) &
    (df["confidence"] * 100 >= min_conf)
)
if search:
    mask &= df["filename"].str.contains(search, case=False, na=False)

df_filtered = df[mask].copy()

# -----------------------------------------------------------------------
# Métriques de synthèse
# -----------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Affichés / Total",    f"{len(df_filtered)} / {len(df)}")
m2.metric("Classes distinctes",  df_filtered["label"].nunique() if len(df_filtered) else 0)
m3.metric("Confiance moyenne",   f"{df_filtered['confidence'].mean()*100:.1f} %" if len(df_filtered) else "—")
m4.metric("Confiance médiane",   f"{df_filtered['confidence'].median()*100:.1f} %" if len(df_filtered) else "—")

st.divider()

# -----------------------------------------------------------------------
# Tableau
# -----------------------------------------------------------------------
display_df = df_filtered[["timestamp", "filename", "label_fr", "confidence_pct", "keywords"]].rename(columns={
    "timestamp":      "Heure",
    "filename":       "Fichier",
    "label_fr":       "Classe prédite",
    "confidence_pct": "Confiance",
    "keywords":       "Mots-clés",
})

# Affichage avec badges couleur via st.dataframe styler
st.dataframe(display_df, use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------
# Export
# -----------------------------------------------------------------------
csv_buf = io.StringIO()
df_filtered.drop(columns=["confidence_pct"], errors="ignore").to_csv(
    csv_buf, index=False, encoding="utf-8"
)
st.download_button(
    label="⬇️ Exporter l'historique filtré (CSV)",
    data=csv_buf.getvalue().encode("utf-8"),
    file_name=f"cnps_historique_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    mime="text/csv",
)