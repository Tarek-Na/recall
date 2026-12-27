"""Understanding requests that do not name the item, with a small embedding model.

all-MiniLM-L6-v2 (22M parameters, 91 MB, Apache-2.0) turns the sentence and a
short description of each item into vectors and picks the closest. It runs
locally, about 21 ms per sentence on the development laptop's CPU.

Chosen by measurement (results/ITEM_PICKER.md): with the word list as a
cross-check it got 41 of 46 held-out sentences right and none wrong, against
30 for the word list alone and 30-31 for Qwen2.5-0.5B, a small LLM 100x
slower. The threshold below was tuned on the other half of the same sentences.

The model never decides alone: :func:`assistant.intent.resolve` lets the word
list overrule it ("I found my glasses" cancels) and asks when the two disagree.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "all-MiniLM-L6-v2"

THRESHOLD = 0.359
"""Cosine similarity below which the model abstains. Tuned in experiments/item_picker.py."""

# Written from what each item *is*, before any test sentence was seen. Keep in
# step with experiments/item_picker.py, or the measured threshold no longer applies.
DESCRIPTIONS = {
    "glasses": "glasses, eyeglasses or spectacles, worn on the face to see clearly and to read",
    "keys": "keys on a keyring, metal keys to lock and unlock the doors or start the car",
    "phone": "a mobile phone or smartphone, used to call people, send messages and look at photos",
    "remote": "the TV remote control, with buttons to switch on the television, change channel and volume",
    "wallet": "a wallet or purse that holds money, cash, bank cards and an ID card",
}


class MiniLMPicker:
    """``pick(text)`` returns an item label, or ``None`` when unsure."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, threshold: float = THRESHOLD) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.threshold = float(threshold)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).eval()
        self._labels = list(DESCRIPTIONS)
        self._items = self._embed(list(DESCRIPTIONS.values()))

    def _embed(self, texts):
        torch = self._torch
        with torch.inference_mode():
            batch = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            vectors = (hidden * mask).sum(1) / mask.sum(1)
            return torch.nn.functional.normalize(vectors, dim=-1)

    def similarities(self, text: str) -> dict[str, float]:
        return dict(zip(self._labels, (self._embed([text]) @ self._items.T)[0].tolist()))

    def pick(self, text: str) -> str | None:
        scores = self.similarities(text)
        best = max(scores, key=scores.get)
        return best if scores[best] >= self.threshold else None
