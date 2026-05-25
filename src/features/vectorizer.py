"""
Vectorisation TF-IDF pour le modèle baseline.

Ce module centralise la création et la sérialisation du vectoriseur TF-IDF
utilisé avant SVM / LogisticRegression.
"""
import logging
import pickle
from pathlib import Path
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import spmatrix

logger = logging.getLogger(__name__)

# Stopwords français inclus dans scikit-learn (complétés par nos stopwords custom)
from src.preprocessing.text_cleaner import STOPWORDS

TFIDF_PARAMS = dict(
    analyzer="word",
    ngram_range=(1, 2),     # unigrammes + bigrammes
    max_features=50_000,    # vocabulaire limité pour éviter l'overfitting
    sublinear_tf=True,      # log(TF+1) — réduit l'impact des mots très fréquents
    min_df=2,               # ignore les termes apparus dans < 2 documents
    max_df=0.95,            # ignore les termes trop fréquents (> 95% des docs)
    stop_words=list(STOPWORDS),
    strip_accents=None,     # conserver les accents (importants en français)
    token_pattern=r"(?u)\b[a-zàâäéèêëîïôùûüœçæ][a-zàâäéèêëîïôùûüœçæ'\-]{1,}\b",
)


class TFIDFVectorizer:
    """Wrapper autour de TfidfVectorizer avec sauvegarde/chargement.

    Exemple ::

        vec = TFIDFVectorizer()
        X_train = vec.fit_transform(train_texts)
        X_test  = vec.transform(test_texts)
        vec.save("models/tfidf.pkl")
    """

    def __init__(self, **kwargs):
        params = {**TFIDF_PARAMS, **kwargs}
        self._vectorizer = TfidfVectorizer(**params)

    def fit_transform(self, texts: List[str]) -> spmatrix:
        logger.info("Ajustement TF-IDF sur %d documents…", len(texts))
        X = self._vectorizer.fit_transform(texts)
        logger.info(
            "Vocabulaire TF-IDF : %d termes, matrice %s",
            len(self._vectorizer.vocabulary_),
            X.shape,
        )
        return X

    def transform(self, texts: List[str]) -> spmatrix:
        return self._vectorizer.transform(texts)

    def save(self, path: "str | Path") -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._vectorizer, f)
        logger.info("Vectoriseur TF-IDF sauvegardé → %s", path)

    @classmethod
    def load(cls, path: "str | Path") -> "TFIDFVectorizer":
        path = Path(path)
        with open(path, "rb") as f:
            sk_vec = pickle.load(f)
        instance = cls.__new__(cls)
        instance._vectorizer = sk_vec
        logger.info("Vectoriseur TF-IDF chargé ← %s", path)
        return instance

    @property
    def sklearn_vectorizer(self) -> TfidfVectorizer:
        return self._vectorizer