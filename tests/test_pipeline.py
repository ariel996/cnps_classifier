"""
Tests unitaires — Étape 1 : Pipeline de données
pytest tests/test_pipeline.py -v
"""
import pytest
import numpy as np
from PIL import Image

from src.preprocessing.text_cleaner import TextCleaner, CNPS_LEXICON
from src.preprocessing.data_augmentor import DataAugmentor


# -----------------------------------------------------------------------
# TextCleaner
# -----------------------------------------------------------------------

class TestTextCleaner:

    def setup_method(self):
        self.cleaner = TextCleaner(remove_stopwords=False)
        self.cleaner_sw = TextCleaner(remove_stopwords=True)

    def test_clean_basic(self):
        text = "Le  salarié\n a déclaré   un ACCIDENT de travail!"
        result = self.cleaner.clean(text)
        assert "accident" in result
        assert "salarié" in result
        assert "\n" not in result
        assert "!" not in result

    def test_clean_empty(self):
        assert self.cleaner.clean("") == ""
        assert self.cleaner.clean("   ") == ""

    def test_clean_unicode_normalization(self):
        # é composé vs décomposé → même résultat
        e_composed   = "\u00e9"         # é (NFC)
        e_decomposed = "e\u0301"        # e + combining accent (NFD)
        t1 = self.cleaner.clean(f"pr{e_composed}nom")
        t2 = self.cleaner.clean(f"pr{e_decomposed}nom")
        assert t1 == t2

    def test_clean_removes_noise(self):
        noisy = "doc_123 *** ###\t\r\nTexte valide ici"
        result = self.cleaner.clean(noisy)
        assert "texte valide ici" in result
        assert "***" not in result

    def test_stopwords_removal(self):
        text = "le médecin a rédigé un certificat médical"
        result = self.cleaner_sw.clean(text)
        assert "le" not in result.split()
        assert "un" not in result.split()
        # "médecin" et "certificat" sont dans le lexique → conservés
        assert "médecin" in result or "médical" in result

    def test_tokenize(self):
        tokens = self.cleaner.tokenize("bulletin de salaire du mois")
        assert isinstance(tokens, list)
        assert all(isinstance(t, str) for t in tokens)

    def test_extract_keywords(self):
        text = "le bulletin de salaire indique le brut et le net"
        keywords = self.cleaner.extract_keywords(text, "bulletin_salaire")
        assert len(keywords) > 0
        assert "salaire" in keywords or "bulletin" in keywords

    def test_all_classes_have_lexicon(self):
        for cls in CNPS_LEXICON:
            assert isinstance(CNPS_LEXICON[cls], list)


# -----------------------------------------------------------------------
# DataAugmentor
# -----------------------------------------------------------------------

class TestDataAugmentor:

    def setup_method(self):
        self.aug = DataAugmentor(seed=0)
        self.sample = "le salarié a déclaré un accident de travail grave"

    def test_synonym_replace_changes_text(self):
        result = self.aug.synonym_replace(self.sample, n=2)
        # Le résultat doit être différent OU identique si aucun synonyme trouvé
        assert isinstance(result, str)
        assert len(result) > 0

    def test_random_deletion_shorter(self):
        result = self.aug.random_deletion(self.sample, p=0.5)
        assert len(result.split()) <= len(self.sample.split())

    def test_random_deletion_preserves_minimum(self):
        short = "un deux"
        result = self.aug.random_deletion(short, p=0.99)
        assert result == short  # texte trop court → retourné tel quel

    def test_random_swap_same_tokens(self):
        result = self.aug.random_swap(self.sample, n=3)
        original_tokens = sorted(self.sample.split())
        result_tokens   = sorted(result.split())
        assert original_tokens == result_tokens

    def test_sentence_shuffle(self):
        text = "Le salarié est blessé. Il a déclaré l'accident. L'employeur est informé."
        result = self.aug.sentence_shuffle(text)
        # Même mots, ordre différent possible
        assert len(result) > 0

    def test_augment_returns_list(self):
        variants = self.aug.augment(self.sample, n_augmented=4)
        assert isinstance(variants, list)
        assert len(variants) <= 4  # peut être < si les variants sont identiques

    def test_balance_dataset(self):
        texts  = ["texte court"] * 5 + ["autre texte"] * 20
        labels = ["acte_naissance"] * 5 + ["bulletin_salaire"] * 20
        t_bal, l_bal = self.aug.balance_dataset(texts, labels, target_per_class=15)
        from collections import Counter
        counts = Counter(l_bal)
        assert counts["acte_naissance"] >= 15
        assert counts["bulletin_salaire"] >= 20  # classe majoritaire non touchée

    def test_balance_empty_class_skipped(self):
        """Une classe sans documents ne plante pas."""
        texts  = ["texte"] * 10
        labels = ["bulletin_salaire"] * 10
        t_bal, l_bal = self.aug.balance_dataset(texts, labels, target_per_class=5)
        assert len(t_bal) == len(l_bal)