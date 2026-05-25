"""
Nettoyage et normalisation du texte extrait par OCR.

Fonctionnalités :
- Normalisation unicode (NFC)
- Mise en minuscules
- Suppression des artefacts OCR (caractères non alphanumériques parasites)
- Suppression optionnelle des stopwords (français + anglais)
- Lexique métier CNPS : mots discriminants par classe de document
- Extraction des mots-clés pour l'interprétabilité
"""
import re
import unicodedata
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Stopwords
# -----------------------------------------------------------------------

STOPWORDS_FR: set = {
    "le", "la", "les", "de", "du", "des", "un", "une", "en", "et", "est",
    "il", "elle", "ils", "elles", "nous", "vous", "je", "tu", "ce", "se",
    "à", "au", "aux", "par", "sur", "sous", "dans", "avec", "pour", "que",
    "qui", "ne", "pas", "plus", "ou", "si", "car", "mais", "donc", "or",
    "ni", "y", "a", "ont", "été", "être", "avoir", "faire", "vers",
    "dont", "son", "sa", "ses", "mon", "ma", "mes", "ton", "ta", "tes",
    "leur", "leurs", "cet", "cette", "ces", "tout", "tous", "toute", "toutes",
    "même", "aussi", "très", "bien", "moins", "lors", "après",
    "avant", "entre", "contre", "comme", "selon", "afin", "ainsi",
    "alors", "quand", "où", "jusqu", "depuis", "dès", "chez",
}

STOPWORDS_EN: set = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "of", "to", "in", "for",
    "on", "with", "at", "by", "from", "as", "it", "its", "this", "that",
    "and", "or", "but", "not", "no", "so", "if", "then", "than", "when",
}

STOPWORDS: set = STOPWORDS_FR | STOPWORDS_EN

# -----------------------------------------------------------------------
# Lexique métier CNPS — mots discriminants par classe
# Ces mots sont préservés même quand remove_stopwords=True.
# Ils servent aussi à l'interprétabilité des prédictions.
# -----------------------------------------------------------------------

CNPS_LEXICON: Dict[str, List[str]] = {
    "acte_naissance": [
        "naissance", "né", "née", "extrait", "état civil", "mairie",
        "registre", "acte", "nommé", "prénommé", "parent",
    ],
    "formulaire_pension_retraite": [
        "retraite", "pension", "cotisation", "départ", "retraité",
        "vieillesse", "caisse", "prestataire", "bénéficiaire", "rente",
    ],
    "declaration_accident_travail": [
        "accident", "travail", "blessure", "lésion", "employeur",
        "victime", "déclaration", "sinistre", "chantier", "tat",
    ],
    "certificat_medical": [
        "médical", "médecin", "certificat", "docteur", "diagnostic",
        "maladie", "soin", "traitement", "ordonnance", "prescription",
        "pathologie", "arrêt", "incapacité temporaire",
    ],
    "fiche_immatriculation": [
        "immatriculation", "matricule", "numéro", "affilié",
        "adhésion", "inscription", "identifiant", "cnps",
    ],
    "bulletin_salaire": [
        "salaire", "bulletin", "brut", "net", "cotisation",
        "employeur", "employé", "paie", "rémunération", "smic",
        "retenue", "prélèvement", "indemnité", "prime",
    ],
    "acte_mariage_deces": [
        "mariage", "décès", "époux", "épouse", "défunt", "mort",
        "union", "célébration", "veuf", "veuve", "conjoint",
    ],
    "demande_remboursement_soins": [
        "remboursement", "soins", "facture", "prescription",
        "ordonnance", "pharmacie", "frais", "hospitalisation",
        "prestation", "dépenses",
    ],
    "attestation_travail": [
        "attestation", "emploi", "contrat", "employeur", "poste",
        "fonction", "période", "exercé", "travaillé", "certifie",
    ],
    "formulaire_invalidite_deces": [
        "invalidité", "incapacité", "infirmité", "décès",
        "taux", "permanente", "partielle", "totale", "rente invalidité",
    ],
    "autre": [],
}


class TextCleaner:
    """Nettoie et normalise le texte OCR pour la classification.

    Exemple d'utilisation ::

        cleaner = TextCleaner(remove_stopwords=False)
        texte_propre = cleaner.clean(texte_brut_ocr)
        mots_cles = cleaner.extract_keywords(texte_propre, "bulletin_salaire")
    """

    def __init__(
        self,
        remove_stopwords: bool = False,
        keep_lexicon: bool = True,
    ):
        """
        Args:
            remove_stopwords: si True, supprime les stopwords du texte.
                Conseil : laisser False pour TF-IDF (il gère ses propres stop_words) ;
                mettre True pour compter des tokens utiles manuellement.
            keep_lexicon: si True, les mots du lexique CNPS ne sont jamais
                supprimés, même si ce sont des stopwords.
        """
        self.remove_stopwords = remove_stopwords
        self.keep_lexicon = keep_lexicon

        # Ensemble plat de tous les mots du lexique
        self._lexicon_words: set = {
            token.lower()
            for words in CNPS_LEXICON.values()
            for phrase in words
            for token in phrase.split()
        }

    # ------------------------------------------------------------------
    # Méthodes publiques
    # ------------------------------------------------------------------

    def clean(self, text: str) -> str:
        """Pipeline complet de nettoyage du texte OCR.

        Étapes :
        1. Normalisation unicode (NFC)
        2. Mise en minuscules
        3. Retours à la ligne → espaces
        4. Suppression des caractères non alphanumériques ni apostrophe
        5. Suppression des séquences numériques isolées (artefacts OCR)
        6. Condensation des espaces multiples
        7. Suppression optionnelle des stopwords

        Args:
            text: texte brut issu de l'OCR.

        Returns:
            Texte normalisé.
        """
        if not text:
            return ""

        # 1. Unicode NFC
        text = unicodedata.normalize("NFC", text)

        # 2. Minuscules
        text = text.lower()

        # 3. Retours à la ligne et tabulations → espace
        text = re.sub(r"[\r\n\t]+", " ", text)

        # 4. Garde : lettres (y compris accents), chiffres, apostrophe, espace
        text = re.sub(r"[^a-zàâäéèêëîïôùûüœçæ0-9'\s-]", " ", text)

        # 5. Séquences purement numériques très courtes (≤ 3 chiffres isolés)
        #    → souvent artefacts OCR (numéros de page, tirets…)
        text = re.sub(r"(?<!\w)\d{1,3}(?!\w)", " ", text)

        # 6. Espaces multiples → un seul
        text = re.sub(r"\s+", " ", text).strip()

        # 7. Suppression des stopwords (optionnelle)
        if self.remove_stopwords:
            text = self._filter_stopwords(text)

        return text

    def tokenize(self, text: str) -> List[str]:
        """Retourne la liste de tokens après nettoyage."""
        return self.clean(text).split()

    def extract_keywords(self, text: str, label: str) -> List[str]:
        """Extrait les mots-clés du lexique CNPS présents dans le texte.

        Utile pour l'affichage d'une explication humaine de la prédiction.

        Args:
            text: texte nettoyé.
            label: classe de document (clé de CNPS_LEXICON).

        Returns:
            Liste des mots-clés du lexique trouvés dans le texte.
        """
        tokens = set(self.tokenize(text))
        found = []
        for phrase in CNPS_LEXICON.get(label, []):
            phrase_tokens = set(phrase.lower().split())
            if phrase_tokens.issubset(tokens):
                found.append(phrase)
        return found

    # ------------------------------------------------------------------
    # Méthodes privées
    # ------------------------------------------------------------------

    def _filter_stopwords(self, text: str) -> str:
        """Supprime les stopwords du texte (en préservant le lexique CNPS)."""
        tokens = text.split()
        if self.keep_lexicon:
            filtered = [
                t for t in tokens
                if t not in STOPWORDS or t in self._lexicon_words
            ]
        else:
            filtered = [t for t in tokens if t not in STOPWORDS]
        return " ".join(filtered)