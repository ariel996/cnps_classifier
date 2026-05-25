"""
Application Streamlit CNPS — Page d'accueil.

Démarrage :
    streamlit run app/main.py

L'application expose 4 pages via la navigation latérale :
  1. Classifier       — upload + prédiction d'un document
  2. Classification par lot — traitement de plusieurs fichiers
  3. Historique       — tableau des prédictions de la session
  4. Tableau de bord  — statistiques et visualisations
"""
import streamlit as st

st.set_page_config(
    page_title="CNPS — Classifier de documents",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------
# Initialisation de l'état de session partagé entre les pages
# -----------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state["history"] = []          # liste de dicts de résultats

if "api_status" not in st.session_state:
    st.session_state["api_status"] = {"loaded": False, "model_type": "—"}

# -----------------------------------------------------------------------
# Vérification du statut de l'API (mise en cache 10 s)
# -----------------------------------------------------------------------
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

@st.cache_data(ttl=10)
def _fetch_api_status():
    try:
        from app.utils.api_client import health
        data = health()
        return {"loaded": data.get("model_loaded", False),
                "model_type": data.get("model_type", "—"),
                "ok": True}
    except Exception:
        return {"loaded": False, "model_type": "—", "ok": False}

status = _fetch_api_status()
st.session_state["api_status"] = status

# -----------------------------------------------------------------------
# Sidebar — statut + navigation
# -----------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4f/Flag_of_Cameroon.svg/120px-Flag_of_Cameroon.svg.png",
        width=50,
    )
    st.title("CNPS Classifier")
    st.caption("Caisse Nationale de Prévoyance Sociale · Cameroun")
    st.divider()

    if status["ok"] and status["loaded"]:
        st.success(f"API connectée · modèle **{status['model_type']}**")
    elif status["ok"]:
        st.warning("API disponible mais modèle non chargé")
    else:
        st.error("API non disponible — démarrez le serveur FastAPI")

    st.divider()
    n_hist = len(st.session_state["history"])
    st.metric("Documents classifiés (session)", n_hist)

# -----------------------------------------------------------------------
# Page d'accueil
# -----------------------------------------------------------------------
st.title("🏥 CNPS — Classification automatique de documents")
st.markdown(
    """
    Bienvenue dans l'outil de classification automatique de documents administratifs
    de la **Caisse Nationale de Prévoyance Sociale (CNPS)** du Cameroun.

    ### Comment utiliser l'application ?

    | Page | Description |
    |---|---|
    | **📄 Classifier** | Uploadez un PDF ou une image — le modèle identifie automatiquement la classe du document |
    | **📦 Lot** | Traitez plusieurs documents simultanément et exportez les résultats |
    | **📋 Historique** | Consultez toutes les classifications de la session en cours |
    | **📊 Tableau de bord** | Statistiques et visualisations sur les documents traités |

    ### Classes de documents supportées
    """
)

CLASSES_INFO = {
    "🟢 Acte de naissance":               "acte_naissance",
    "🔵 Formulaire pension / retraite":   "formulaire_pension_retraite",
    "🔴 Déclaration accident de travail": "declaration_accident_travail",
    "🟣 Certificat médical":              "certificat_medical",
    "🟠 Fiche d'immatriculation":         "fiche_immatriculation",
    "🔵 Bulletin de salaire":             "bulletin_salaire",
    "🟤 Acte de mariage / décès":         "acte_mariage_deces",
    "🩷 Demande de remboursement soins":  "demande_remboursement_soins",
    "🩶 Attestation de travail":          "attestation_travail",
    "🟧 Formulaire invalidité / décès":   "formulaire_invalidite_deces",
    "⚫ Autre":                           "autre",
}

cols = st.columns(3)
for i, (label, code) in enumerate(CLASSES_INFO.items()):
    cols[i % 3].markdown(f"- {label}")

st.info(
    "**Formats acceptés :** PDF, PNG, JPG, JPEG, TIFF, BMP · **Taille max :** 20 Mo",
    icon="ℹ️",
)