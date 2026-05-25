"""
Augmentation de données textuelles pour compenser le faible volume par classe.

Techniques implémentées :
- Remplacement par synonymes (dictionnaire administratif français)
- Suppression aléatoire de tokens (random deletion)
- Échange aléatoire de tokens (random swap)
- Mélange de phrases (sentence shuffle)
- Combinaisons des techniques ci-dessus

Objectif : atteindre un nombre minimum de documents par classe sans collecter
de nouvelles données (utile en phase de prototypage CNPS).
"""
import logging
import random
import re
from collections import Counter
from typing import Callable, List, Tuple

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Dictionnaire de synonymes administratifs (français camerounais)
# -----------------------------------------------------------------------

SYNONYMES = {
    "employeur": ["entreprise", "société", "organisme employeur", "patron"],
    "employé":   ["salarié", "travailleur", "agent", "personnel"],
    "salaire":   ["rémunération", "traitement", "paie", "rétribution"],
    "accident":  ["incident", "sinistre", "événement accidentel"],
    "médecin":   ["docteur", "praticien", "spécialiste médical"],
    "maladie":   ["pathologie", "affection", "trouble médical"],
    "retraite":  ["pension vieillesse", "cessation d'activité"],
    "cotisation":["contribution", "versement", "prélèvement"],
    "certificat":["attestation", "document officiel", "justificatif"],
    "remboursement": ["indemnisation", "prise en charge", "règlement"],
    "naissance": ["venue au monde", "acte de naissance"],
    "mariage":   ["union", "noces", "cérémonie"],
    "décès":     ["mort", "disparition", "décès constaté"],
    "invalidité":["incapacité permanente", "inaptitude", "infirmité"],
    "immatriculation": ["affiliation", "inscription cnps"],
    "soins":     ["traitement médical", "prise en charge sanitaire"],
    "blessure":  ["lésion", "traumatisme", "plaie"],
    "pension":   ["rente", "allocation", "prestation vieillesse"],
    "facture":   ["note de frais", "décompte", "mémoire de frais"],
    "contrat":   ["convention", "accord", "engagement"],
}


class DataAugmentor:
    """Augmente un corpus de textes courts par plusieurs techniques.

    Exemple d'utilisation ::

        from src.preprocessing import DataAugmentor

        aug = DataAugmentor(seed=42)
        variantes = aug.augment("le salarié a déclaré un accident de travail", n_augmented=4)
        # → 4 versions légèrement modifiées du texte original
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------
    # Techniques individuelles
    # ------------------------------------------------------------------

    def synonym_replace(self, text: str, n: int = 2) -> str:
        """Remplace jusqu'à n mots par un synonyme aléatoire.

        Priorité aux mots présents dans le dictionnaire SYNONYMES.
        """
        tokens = text.split()
        indices = list(range(len(tokens)))
        self.rng.shuffle(indices)
        replaced = 0
        for i in indices:
            if replaced >= n:
                break
            word = tokens[i].lower()
            if word in SYNONYMES:
                tokens[i] = self.rng.choice(SYNONYMES[word])
                replaced += 1
        return " ".join(tokens)

    def random_deletion(self, text: str, p: float = 0.10) -> str:
        """Supprime chaque token avec probabilité p.

        Conserve au minimum 5 tokens pour ne pas vider le texte.
        """
        tokens = text.split()
        if len(tokens) <= 5:
            return text
        kept = [t for t in tokens if self.rng.random() > p]
        return " ".join(kept) if kept else text

    def random_swap(self, text: str, n: int = 2) -> str:
        """Échange n paires de tokens aléatoires dans le texte."""
        tokens = text.split()
        if len(tokens) < 4:
            return text
        for _ in range(n):
            i, j = self.rng.sample(range(len(tokens)), 2)
            tokens[i], tokens[j] = tokens[j], tokens[i]
        return " ".join(tokens)

    def sentence_shuffle(self, text: str) -> str:
        """Mélange l'ordre des phrases (simule une variation de présentation)."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) < 2:
            return text
        self.rng.shuffle(sentences)
        return " ".join(sentences)

    # ------------------------------------------------------------------
    # Pipeline d'augmentation
    # ------------------------------------------------------------------

    def augment(self, text: str, n_augmented: int = 4) -> List[str]:
        """Génère n_augmented variantes d'un texte en appliquant des techniques variées.

        Les techniques sont appliquées en rotation, avec des combinaisons
        pour maximiser la diversité.

        Args:
            text: texte original nettoyé (après TextCleaner).
            n_augmented: nombre de variantes à produire.

        Returns:
            Liste de textes augmentés (ne contient pas le texte original).

        Exemple de sortie ::

            ["le travailleur a signalé un sinistre de travail",
             "le salarié déclaré a accident de travail",
             ...]
        """
        # Registre de toutes les techniques (simples + combinaisons)
        techniques: List[Callable[[str], str]] = [
            lambda t: self.synonym_replace(t, n=2),
            lambda t: self.random_deletion(t, p=0.10),
            lambda t: self.random_swap(t, n=2),
            lambda t: self.sentence_shuffle(t),
            # Combinaisons pour plus de diversité
            lambda t: self.synonym_replace(self.random_deletion(t, p=0.05), n=1),
            lambda t: self.random_swap(self.synonym_replace(t, n=1), n=1),
            lambda t: self.sentence_shuffle(self.synonym_replace(t, n=2)),
        ]

        augmented = []
        for i in range(n_augmented):
            tech = techniques[i % len(techniques)]
            variant = tech(text)
            if variant != text:
                augmented.append(variant)

        return augmented

    def balance_dataset(
        self,
        texts: List[str],
        labels: List[str],
        target_per_class: int = 100,
    ) -> Tuple[List[str], List[str]]:
        """Équilibre le dataset en augmentant les classes minoritaires.

        Pour chaque classe avec moins de target_per_class exemples, génère
        des variantes augmentées jusqu'à atteindre le seuil.

        Args:
            texts: liste des textes nettoyés.
            labels: liste des étiquettes (même ordre que texts).
            target_per_class: nombre minimum d'exemples par classe.

        Returns:
            Tuple (texts_balanced, labels_balanced) équilibré.

        Exemple ::

            texts_bal, labels_bal = aug.balance_dataset(texts, labels, target_per_class=80)
            # Toutes les classes auront au moins 80 exemples.
        """
        counts = Counter(labels)
        logger.info("Distribution avant équilibrage : %s", dict(counts))

        aug_texts = list(texts)
        aug_labels = list(labels)

        for label, count in counts.items():
            if count >= target_per_class:
                logger.info("Classe '%s' : %d exemples — OK", label, count)
                continue

            needed = target_per_class - count
            logger.info(
                "Classe '%s' : %d exemples → génération de %d variantes…",
                label, count, needed,
            )

            # Textes source de cette classe
            source_texts = [t for t, l in zip(texts, labels) if l == label]
            generated = 0

            while generated < needed:
                src = self.rng.choice(source_texts)
                batch = self.augment(src, n_augmented=min(4, needed - generated))
                for variant in batch:
                    aug_texts.append(variant)
                    aug_labels.append(label)
                    generated += 1
                    if generated >= needed:
                        break

        final_counts = Counter(aug_labels)
        logger.info("Distribution après équilibrage : %s", dict(final_counts))
        return aug_texts, aug_labels