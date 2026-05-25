"""
Page 4 — Tableau de bord statistique.

Fonctionnalités :
- Distribution des classes (camembert + barres)
- Histogramme des scores de confiance
- Heatmap des classes par tranche de confiance
- Taux de confiance moyen par classe
- Alertes sur les documents à faible confiance (< 55%)
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pandas as pd
import streamlit as st

from app.utils.display import CLASS_LABELS_FR, CLASS_COLORS

st.set_page_config(page_title="Tableau de bord · CNPS", page_icon="📊", layout="wide")

with st.sidebar:
    st.title("📊 Tableau de bord")
    st.caption("Statistiques sur les documents classifiés durant la session.")

st.title("📊 Tableau de bord")

hist = st.session_state.get("history", [])

if not hist:
    st.info("Aucune donnée disponible. Classifiez des documents pour voir les statistiques.")
    st.stop()

df = pd.DataFrame(hist)
df["label_fr"] = df["label"].map(lambda l: CLASS_LABELS_FR.get(l, l))
df["confidence_pct"] = df["confidence"] * 100

# -----------------------------------------------------------------------
# KPIs en haut
# -----------------------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Documents traités",   len(df))
k2.metric("Classes distinctes",  df["label"].nunique())
k3.metric("Confiance moyenne",   f"{df['confidence_pct'].mean():.1f} %")
k4.metric("Haute confiance (≥80%)", f"{(df['confidence_pct'] >= 80).sum()} docs")
k5.metric("Faible confiance (<55%)", f"{(df['confidence_pct'] < 55).sum()} docs")

st.divider()

# -----------------------------------------------------------------------
# Ligne 1 : Distribution + Confiance par classe
# -----------------------------------------------------------------------
col_dist, col_conf = st.columns(2)

with col_dist:
    st.subheader("Distribution des classes")
    counts = df["label_fr"].value_counts().reset_index()
    counts.columns = ["Classe", "Nombre"]

    try:
        import plotly.express as px
        fig = px.pie(
            counts, names="Classe", values="Nombre",
            color="Classe",
            color_discrete_map={
                CLASS_LABELS_FR.get(k, k): v
                for k, v in CLASS_COLORS.items()
            },
            hole=0.35,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(showlegend=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.bar_chart(counts.set_index("Classe"))

with col_conf:
    st.subheader("Confiance moyenne par classe")
    avg_conf = (
        df.groupby("label_fr")["confidence_pct"]
        .mean()
        .sort_values(ascending=True)
        .reset_index()
    )
    avg_conf.columns = ["Classe", "Confiance moy. (%)"]

    try:
        import plotly.express as px
        fig2 = px.bar(
            avg_conf, x="Confiance moy. (%)", y="Classe",
            orientation="h",
            color="Confiance moy. (%)",
            color_continuous_scale=["#F44336", "#FF9800", "#4CAF50"],
            range_color=[0, 100],
            text="Confiance moy. (%)",
        )
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(
            coloraxis_showscale=False,
            margin=dict(t=20, b=20),
            yaxis_title=None,
        )
        st.plotly_chart(fig2, use_container_width=True)
    except ImportError:
        st.bar_chart(avg_conf.set_index("Classe"))

# -----------------------------------------------------------------------
# Ligne 2 : Histogramme des scores + Évolution temporelle
# -----------------------------------------------------------------------
col_hist, col_time = st.columns(2)

with col_hist:
    st.subheader("Distribution des scores de confiance")
    try:
        import plotly.express as px
        fig3 = px.histogram(
            df, x="confidence_pct", nbins=20,
            labels={"confidence_pct": "Score de confiance (%)"},
            color_discrete_sequence=["#2196F3"],
        )
        fig3.add_vline(x=80, line_dash="dash", line_color="#4CAF50",
                       annotation_text="80%", annotation_position="top right")
        fig3.add_vline(x=55, line_dash="dash", line_color="#F44336",
                       annotation_text="55%", annotation_position="top left")
        fig3.update_layout(margin=dict(t=20, b=20), yaxis_title="Nombre de documents")
        st.plotly_chart(fig3, use_container_width=True)
    except ImportError:
        st.bar_chart(df["confidence_pct"].value_counts().sort_index())

with col_time:
    st.subheader("Documents traités dans la session")
    df_indexed = df.reset_index()
    df_indexed.index += 1
    try:
        import plotly.express as px
        fig4 = px.scatter(
            df_indexed.reset_index(),
            x="index", y="confidence_pct",
            color="label_fr",
            hover_data=["filename"],
            labels={"index": "N° document", "confidence_pct": "Confiance (%)"},
            color_discrete_map={
                CLASS_LABELS_FR.get(k, k): v
                for k, v in CLASS_COLORS.items()
            },
        )
        fig4.add_hline(y=55, line_dash="dot", line_color="#F44336")
        fig4.update_layout(margin=dict(t=20, b=20), showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)
    except ImportError:
        st.line_chart(df_indexed["confidence_pct"])

# -----------------------------------------------------------------------
# Alertes : documents à faible confiance
# -----------------------------------------------------------------------
low_conf = df[df["confidence_pct"] < 55][["filename", "label_fr", "confidence_pct"]]
if not low_conf.empty:
    st.divider()
    st.subheader(f"⚠️ Documents à vérifier ({len(low_conf)})")
    st.caption("Ces documents ont un score de confiance inférieur à 55 % — une vérification manuelle est recommandée.")
    st.dataframe(
        low_conf.rename(columns={
            "filename":       "Fichier",
            "label_fr":       "Classe prédite",
            "confidence_pct": "Confiance (%)",
        }),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.success("Tous les documents ont un score de confiance ≥ 55 %.")