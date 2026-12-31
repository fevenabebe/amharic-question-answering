"""Token F1 and Exact Match (EM), using the same rules as the training notebook.

Usage: python -m src.evaluate predictions.json
where the file is a list of {"prediction": str, "answers": [str, ...]}.
"""
import collections
import json
import re
import sys
import unicodedata


def normalise(text: str) -> str:
    """NFC, lowercase, punctuation (including Ethiopic) to spaces, collapse spaces."""
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match(prediction: str, gold: str) -> float:
    return float(normalise(prediction) == normalise(gold))


def token_f1(prediction: str, gold: str) -> float:
    p, g = normalise(prediction).split(), normalise(gold).split()
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if common == 0:
        return 0.0
    return 2 * common / (len(p) + len(g))


def evaluate(predictions: list[str], references: list[list[str]]) -> dict[str, float]:
    """Average EM and F1, taking the best gold answer for each question."""
    if not predictions or len(predictions) != len(references):
        raise ValueError("predictions and references must be non-empty and of equal length")
    pairs = list(zip(predictions, references))
    return {
        "exact_match": sum(max(exact_match(p, a) for a in refs) for p, refs in pairs) / len(pairs),
        "f1": sum(max(token_f1(p, a) for a in refs) for p, refs in pairs) / len(pairs),
    }


def main(path: str) -> None:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    print(evaluate([r["prediction"] for r in rows], [r["answers"] for r in rows]))


if __name__ == "__main__":
    main(sys.argv[1])
