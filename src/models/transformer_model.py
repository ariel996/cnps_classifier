"""
Fine-tuning de CamemBERT (ou XLM-RoBERTa) pour la classification CNPS.

Choix du modèle :
- camembert-base  : recommandé pour les documents 100% français
- xlm-roberta-base: recommandé pour les documents bilingues FR/EN (contexte Cameroun)

Le fine-tuning suit la stratégie standard Hugging Face :
1. Tokenisation des textes
2. Dataset PyTorch avec DataLoader
3. Entraînement avec AdamW + LR schedule (warmup linéaire)
4. Évaluation par époque (accuracy, F1-macro)
5. Sauvegarde du meilleur modèle (early stopping sur F1-macro)
"""
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Modèles disponibles
# -----------------------------------------------------------------------
MODEL_REGISTRY = {
    "camembert": "camembert-base",
    "xlm-roberta": "xlm-roberta-base",
}

DEFAULT_MODEL = "xlm-roberta"  # bilingue FR/EN → adapté au contexte Cameroun

# -----------------------------------------------------------------------
# Hyperparamètres par défaut
# -----------------------------------------------------------------------
DEFAULT_HPARAMS = dict(
    max_length=256,       # tokens max par document (réduit à 128 si VRAM limité)
    batch_size=16,        # réduire à 8 si OOM
    epochs=5,
    lr=2e-5,              # learning rate recommandé pour fine-tuning BERT
    warmup_ratio=0.1,     # 10% des steps en warmup
    weight_decay=0.01,
    dropout=0.1,
    patience=2,           # early stopping : arrêt si F1 ne progresse pas
)


# -----------------------------------------------------------------------
# Dataset PyTorch
# -----------------------------------------------------------------------

class CNPSDataset(Dataset):
    """Dataset PyTorch pour les documents CNPS tokenisés."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 256,
    ):
        self.labels = labels
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# -----------------------------------------------------------------------
# Classifieur Transformer
# -----------------------------------------------------------------------

class TransformerClassifier:
    """Fine-tuning de CamemBERT / XLM-RoBERTa pour la classification CNPS.

    Exemple d'utilisation ::

        from src.models.transformer_model import TransformerClassifier

        clf = TransformerClassifier(model_name="xlm-roberta", save_dir="models/xlm")
        results = clf.train_evaluate(texts, labels)
        # → {'best_f1_macro': 0.91, 'best_epoch': 3, ...}

        label, score = clf.predict("le salarié déclare un accident de travail")
        print(label, score)
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        save_dir: "str | Path" = "models/transformer",
        hparams: Optional[Dict] = None,
        device: Optional[str] = None,
    ):
        """
        Args:
            model_name: "camembert" ou "xlm-roberta" (ou un chemin HuggingFace).
            save_dir: répertoire de sauvegarde du meilleur modèle.
            hparams: hyperparamètres (surcharge DEFAULT_HPARAMS).
            device: "cpu", "cuda" ou "mps" — auto-détecté si None.
        """
        # Résolution du nom de modèle
        self.model_hf_name = MODEL_REGISTRY.get(model_name, model_name)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.hparams = {**DEFAULT_HPARAMS, **(hparams or {})}

        # Device
        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        logger.info("Device : %s", self.device)

        self.label_encoder = LabelEncoder()
        self.tokenizer = None
        self.model = None
        self.id2label: Dict[int, str] = {}

    # ------------------------------------------------------------------
    # Chargement du modèle
    # ------------------------------------------------------------------

    def _load_model(self, num_labels: int) -> None:
        """Charge le tokeniseur et le modèle pré-entraîné."""
        logger.info("Chargement de '%s' (%d classes)…", self.model_hf_name, num_labels)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_hf_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_hf_name,
            num_labels=num_labels,
            hidden_dropout_prob=self.hparams["dropout"],
            attention_probs_dropout_prob=self.hparams["dropout"],
        )
        self.model.to(self.device)

    # ------------------------------------------------------------------
    # Entraînement
    # ------------------------------------------------------------------

    def train_evaluate(
        self,
        texts: List[str],
        labels: List[str],
        test_size: float = 0.2,
    ) -> Dict:
        """Fine-tune le modèle et évalue sur un jeu de test.

        Args:
            texts: textes nettoyés.
            labels: étiquettes.
            test_size: fraction pour le jeu de test.

        Returns:
            Dictionnaire de métriques : best_f1_macro, best_epoch, test_accuracy, …
        """
        # Encodage des labels
        y_enc = self.label_encoder.fit_transform(labels)
        self.id2label = {i: c for i, c in enumerate(self.label_encoder.classes_)}
        num_labels = len(self.label_encoder.classes_)

        # Split stratifié
        X_train, X_test, y_train, y_test = train_test_split(
            texts, y_enc,
            test_size=test_size,
            stratify=y_enc,
            random_state=42,
        )

        # Chargement du modèle
        self._load_model(num_labels)

        hp = self.hparams
        train_ds = CNPSDataset(X_train, list(y_train), self.tokenizer, hp["max_length"])
        test_ds  = CNPSDataset(X_test,  list(y_test),  self.tokenizer, hp["max_length"])

        train_loader = DataLoader(train_ds, batch_size=hp["batch_size"], shuffle=True)
        test_loader  = DataLoader(test_ds,  batch_size=hp["batch_size"])

        # Optimiseur + scheduler
        total_steps = len(train_loader) * hp["epochs"]
        warmup_steps = int(total_steps * hp["warmup_ratio"])

        optimizer = AdamW(
            self.model.parameters(),
            lr=hp["lr"],
            weight_decay=hp["weight_decay"],
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        best_f1 = 0.0
        best_epoch = 0
        patience_counter = 0

        logger.info("=" * 55)
        logger.info("Fine-tuning %s — %d époques", self.model_hf_name, hp["epochs"])
        logger.info("  Train : %d | Test : %d | Batch : %d", len(X_train), len(X_test), hp["batch_size"])
        logger.info("=" * 55)

        for epoch in range(1, hp["epochs"] + 1):
            # --- Entraînement ---
            self.model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)

            # --- Évaluation ---
            val_metrics = self._evaluate(test_loader)
            f1 = val_metrics["f1_macro"]

            logger.info(
                "Époque %d/%d | loss=%.4f | acc=%.4f | F1-macro=%.4f",
                epoch, hp["epochs"], avg_loss,
                val_metrics["accuracy"], f1,
            )

            # Early stopping + sauvegarde du meilleur modèle
            if f1 > best_f1:
                best_f1 = f1
                best_epoch = epoch
                patience_counter = 0
                self._save_checkpoint()
                logger.info("  ✓ Nouveau meilleur modèle sauvegardé (F1=%.4f)", best_f1)
            else:
                patience_counter += 1
                if patience_counter >= hp["patience"]:
                    logger.info("Early stopping à l'époque %d.", epoch)
                    break

        # Rechargement du meilleur checkpoint
        self._load_checkpoint()
        final_metrics = self._evaluate(test_loader)

        logger.info("─" * 55)
        logger.info("Meilleure époque : %d | F1-macro : %.4f", best_epoch, best_f1)
        logger.info("Test final  → acc=%.4f | F1-macro=%.4f | F1-weighted=%.4f",
                    final_metrics["accuracy"], final_metrics["f1_macro"], final_metrics["f1_weighted"])
        logger.info("─" * 55)

        return {
            "best_epoch":      best_epoch,
            "best_f1_macro":   best_f1,
            "test_accuracy":   final_metrics["accuracy"],
            "test_f1_macro":   final_metrics["f1_macro"],
            "test_f1_weighted":final_metrics["f1_weighted"],
        }

    def _evaluate(self, loader: DataLoader) -> Dict:
        """Évalue le modèle sur un DataLoader."""
        self.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                preds = torch.argmax(outputs.logits, dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch["labels"].cpu().numpy())
        return {
            "accuracy":   float(accuracy_score(all_labels, all_preds)),
            "f1_macro":   float(f1_score(all_labels, all_preds, average="macro",   zero_division=0)),
            "f1_weighted":float(f1_score(all_labels, all_preds, average="weighted", zero_division=0)),
        }

    # ------------------------------------------------------------------
    # Inférence
    # ------------------------------------------------------------------

    def predict(self, text: str) -> Tuple[str, float]:
        """Prédit la classe d'un texte et retourne le score de confiance.

        Args:
            text: texte nettoyé.

        Returns:
            Tuple (label_prédit, score_softmax) entre 0 et 1.
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Modèle non chargé. Appelez train_evaluate() ou load().")
        self.model.eval()
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.hparams["max_length"],
            padding="max_length",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        proba = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        idx = int(np.argmax(proba))
        return self.id2label[idx], float(proba[idx])

    def predict_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        """Inférence en batch."""
        return [self.predict(t) for t in texts]

    # ------------------------------------------------------------------
    # Sauvegarde / chargement
    # ------------------------------------------------------------------

    def _save_checkpoint(self) -> None:
        self.model.save_pretrained(str(self.save_dir))
        self.tokenizer.save_pretrained(str(self.save_dir))
        import json
        with open(self.save_dir / "label_encoder.json", "w") as f:
            import json
            json.dump(self.id2label, f, ensure_ascii=False)

    def _load_checkpoint(self) -> None:
        num_labels = len(self.id2label)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.save_dir), num_labels=num_labels
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.save_dir))

    @classmethod
    def load(cls, save_dir: "str | Path") -> "TransformerClassifier":
        """Charge un modèle fine-tuné depuis un répertoire."""
        import json
        save_dir = Path(save_dir)
        instance = cls.__new__(cls)
        instance.save_dir = save_dir
        instance.hparams = {**DEFAULT_HPARAMS}

        # Détection device
        if torch.cuda.is_available():
            instance.device = torch.device("cuda")
        else:
            instance.device = torch.device("cpu")

        with open(save_dir / "label_encoder.json") as f:
            id2label_raw = json.load(f)
        instance.id2label = {int(k): v for k, v in id2label_raw.items()}
        num_labels = len(instance.id2label)

        instance.tokenizer = AutoTokenizer.from_pretrained(str(save_dir))
        instance.model = AutoModelForSequenceClassification.from_pretrained(
            str(save_dir), num_labels=num_labels
        ).to(instance.device)

        logger.info("Modèle transformer chargé ← %s", save_dir)
        return instance