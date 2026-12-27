"""Which item does a sentence ask for? Word list vs embedding models vs a small LLM.

Run:  python -m experiments.item_picker [picker ...]

Pickers (models are read from ./models, fetched beforehand; nothing is
downloaded here and no text leaves the machine):

* ``wordlist``  -- assistant/intent.py, no model
* ``minilm``    -- all-MiniLM-L6-v2, 22M parameters, sentence embeddings
* ``bge``       -- bge-small-en-v1.5, 33M parameters, sentence embeddings
* ``qwen``      -- Qwen2.5-0.5B-Instruct, 494M parameters, an LLM asked to
                   choose one word from the item list or "none"
* ``<model>+wordlist`` -- the model picks; the word list cross-checks, and if
                   both pick an item and they differ, the assistant asks.

Each model abstains below a confidence threshold, tuned on one half of
experiments/phrases.py and scored on the other half. The score that matters
most is **wrong**: a wrong item named, or an item named when none was asked
for. Asking back costs a little; a wrong item sends the person searching.

Latency is per sentence, one at a time, on this laptop's CPU (i5-1135G7),
with 4 threads (a Raspberry Pi 5 has 4 cores) and with all 8.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from assistant import intent as wordlist_intent

from .phrases import LABELS, PHRASES, split

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = ROOT / "results"
WRONG_COST = 3.0
"""Tuning objective: correct - 3 x wrong. A wrong item costs three right ones."""

# Written from what each item *is*, before looking at any test sentence.
DESCRIPTIONS = {
    "glasses": "glasses, eyeglasses or spectacles, worn on the face to see clearly and to read",
    "keys": "keys on a keyring, metal keys to lock and unlock the doors or start the car",
    "phone": "a mobile phone or smartphone, used to call people, send messages and look at photos",
    "remote": "the TV remote control, with buttons to switch on the television, change channel and volume",
    "wallet": "a wallet or purse that holds money, cash, bank cards and an ID card",
}
REGISTERED = [{"item_id": label, "label": label, "display_name": f"your {label}"} for label in LABELS]


# ---------------------------------------------------------------- pickers --

class WordList:
    name = "wordlist"

    def scores(self, text):
        result = wordlist_intent.resolve(text, REGISTERED)
        if result.kind == wordlist_intent.FIND and len(result.item_ids) == 1:
            return {result.item_ids[0]: 1.0}
        return {}

    def kind(self, text):
        return wordlist_intent.resolve(text, REGISTERED).kind


class Embedder:
    def __init__(self, name, folder, pooling, query_prefix=""):
        from transformers import AutoModel, AutoTokenizer
        self.name, self.pooling, self.prefix = name, pooling, query_prefix
        path = str(MODELS / folder)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval()
        self.items = self._embed(list(DESCRIPTIONS.values()))

    @torch.inference_mode()
    def _embed(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        hidden = self.model(**batch).last_hidden_state
        if self.pooling == "cls":
            vectors = hidden[:, 0]
        else:
            mask = batch["attention_mask"].unsqueeze(-1).float()
            vectors = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(vectors, dim=-1)

    def scores(self, text):
        similarity = (self._embed([self.prefix + text]) @ self.items.T)[0]
        return dict(zip(DESCRIPTIONS, similarity.tolist()))


class SmallLLM:
    name = "qwen"
    OPTIONS = (*LABELS, "none")

    def __init__(self, folder="Qwen2.5-0.5B-Instruct"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = str(MODELS / folder)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                                                          torch_dtype=torch.float32).eval()
        self.option_tokens = [self.tokenizer.encode(option, add_special_tokens=False)[0]
                              for option in self.OPTIONS]
        if len(set(self.option_tokens)) != len(self.OPTIONS):
            raise RuntimeError("two options share a first token; scoring would be ambiguous")

    def _prompt(self, text):
        messages = [
            {"role": "system", "content": "You help an older person with memory problems find their things. "
                                          "The objects you can find are: glasses, keys, phone, remote, wallet."},
            {"role": "user", "content": f'The person said: "{text}"\n'
                                        "Are they asking you to find one of those objects now? If so, which one? "
                                        "If not, or if they want something else, answer none.\n"
                                        "Answer with exactly one word: glasses, keys, phone, remote, wallet or none."},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def scores(self, text):
        batch = self.tokenizer(self._prompt(text), return_tensors="pt")
        logits = self.model(**batch).logits[0, -1]
        probabilities = torch.softmax(logits[self.option_tokens], dim=0).tolist()
        result = dict(zip(self.OPTIONS, probabilities))
        none = result.pop("none")
        # An item's score is its probability; "none" winning means abstain.
        return {k: v for k, v in result.items() if v > none}


# ---------------------------------------------------------------- scoring --

def decide(scores, threshold, margin):
    """The top item, or None if it is not confident and clear enough."""
    if not scores:
        return None
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    top, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    if best < threshold or best - second < margin:
        return None
    return top


def combined(model_pick, text, words: WordList):
    """Model picks; the word list cross-checks. Disagreement means ask."""
    kind = words.kind(text)
    if kind == wordlist_intent.CANCEL:
        return None
    word_pick = next(iter(words.scores(text)), None)
    if word_pick and model_pick and word_pick != model_pick:
        return None
    return model_pick or word_pick


def tally(picks, phrases):
    counts = {"correct": 0, "wrong": 0, "asked": 0}
    by_kind: dict = {}
    mistakes = []
    for pick, (text, answer, kind) in zip(picks, phrases):
        if pick == answer:
            outcome = "correct"
        elif pick is None:
            outcome = "asked"
        else:
            outcome = "wrong"
            mistakes.append({"text": text, "answer": answer, "picked": pick})
        counts[outcome] += 1
        by_kind.setdefault(kind, {"correct": 0, "wrong": 0, "asked": 0})[outcome] += 1
    return {**counts, "n": len(phrases), "by_kind": by_kind, "mistakes": mistakes}


def tune(all_scores, phrases):
    """Threshold and margin that maximise correct - 3 x wrong on the tuning half."""
    values = sorted({v for s in all_scores for v in s.values()})
    thresholds = [-1.0] + values
    best = None
    for threshold in thresholds[:: max(1, len(thresholds) // 200)]:
        for margin in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3):
            result = tally([decide(s, threshold, margin) for s in all_scores], phrases)
            objective = result["correct"] - WRONG_COST * result["wrong"]
            if best is None or objective > best[0]:
                best = (objective, threshold, margin)
    return best[1], best[2]


def latency(picker, phrases, threads):
    torch.set_num_threads(threads)
    picker.scores(phrases[0][0])  # warm-up
    times = []
    for text, _, _ in phrases:
        start = time.perf_counter()
        picker.scores(text)
        times.append(time.perf_counter() - start)
    return {"median_ms": 1000 * statistics.median(times), "max_ms": 1000 * max(times)}


def build(name):
    if name == "wordlist":
        return WordList()
    if name == "minilm":
        return Embedder("minilm", "all-MiniLM-L6-v2", "mean")
    if name == "bge":
        return Embedder("bge", "bge-small-en-v1.5", "cls",
                        "Represent this sentence for searching relevant passages: ")
    if name == "qwen":
        return SmallLLM()
    raise ValueError(name)


def evaluate(name):
    tune_set, score_set = split(PHRASES)
    picker = build(name)
    words = WordList()
    tune_scores = [picker.scores(t) for t, _, _ in tune_set]
    score_scores = [picker.scores(t) for t, _, _ in score_set]
    threshold, margin = (0.5, 0.0) if name == "wordlist" else tune(tune_scores, tune_set)
    picks = [decide(s, threshold, margin) for s in score_scores]
    result = {
        "picker": name, "threshold": threshold, "margin": margin,
        "alone": tally(picks, score_set),
        "with_wordlist": tally([combined(p, t, words) for p, (t, _, _) in zip(picks, score_set)], score_set),
        "parameters": (sum(p.numel() for p in picker.model.parameters()) if hasattr(picker, "model") else 0),
    }
    if name != "wordlist":
        result["latency_4_threads"] = latency(picker, score_set, 4)
        result["latency_8_threads"] = latency(picker, score_set, 8)
    return result


def main(names):
    OUT.mkdir(exist_ok=True)
    path = OUT / "item_picker.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name in names:
        result = evaluate(name)
        results[name] = result
        a, w = result["alone"], result["with_wordlist"]
        print(f"{name:9s} alone: {a['correct']}/{a['n']} correct, {a['wrong']} wrong, {a['asked']} asked | "
              f"+wordlist: {w['correct']} correct, {w['wrong']} wrong, {w['asked']} asked | "
              + (f"{result['latency_4_threads']['median_ms']:.0f} ms (4 thr), "
                 f"{result['latency_8_threads']['median_ms']:.0f} ms (8 thr)" if "latency_4_threads" in result else ""))
        for mistake in a["mistakes"]:
            print(f"    wrong: {mistake['text']!r} -> {mistake['picked']} (should be {mistake['answer']})")
        path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or ["wordlist", "minilm", "bge", "qwen"])
