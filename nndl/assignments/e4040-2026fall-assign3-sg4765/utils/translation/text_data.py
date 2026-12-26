"""Provided Multi30k loading, word tokenization, and fixed vocabularies."""
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a
import numpy as np
from .config import PAD, SOS, EOS, UNK


_TOKENIZER = Tokenizer13a()


def tokenize(text):
    """Use the supplied BLEU tokenizer; preserve case and German characters."""
    return _TOKENIZER(text).split()


def normalize_text(text):
    return " ".join(tokenize(text))


@dataclass
class TranslationData:
    splits: dict
    pairs: dict
    source_vocab: dict
    target_vocab: dict
    manifest: dict
    root: Path

    @property
    def max_decode_steps(self):
        return self.manifest["target_length"] - 1

    @property
    def dataset_id(self):
        return self.manifest["dataset_id"]


def load_translation_data(data_dir="text_data/german_english", include_test=False):
    """Load train/development pairs; held-out test data is staff-only.

    Vocabularies were built from the fixed training subset only. Unseen words
    map to UNK. German inputs end in EOS; English targets include SOS and EOS.
    Original text is retained in ``pairs`` for BLEU and qualitative analysis.
    """
    root = Path(data_dir).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, expected_hash in manifest["vocab_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"{name} differs from the supplied vocabulary")
    source = json.loads((root / "source_vocab.json").read_text(encoding="utf-8"))
    target = json.loads((root / "target_vocab.json").read_text(encoding="utf-8"))
    names = ["train", "development"] + (["test"] if include_test else [])
    pairs, splits = {}, {}
    for name in names:
        path = root / f"{name}.tsv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path.name}; test data is in the instructor distribution.")
        expected = manifest["files"][path.name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"{path.name} differs from the supplied dataset; restore the original file")
        with path.open(newline="", encoding="utf-8") as stream:
            pairs[name] = [(row["german"], row["english"]) for row in csv.DictReader(stream, delimiter="\t")]
        if len(pairs[name]) != expected["rows"]:
            raise ValueError(f"Unexpected row count for {name}")
        x = np.zeros((len(pairs[name]), manifest["source_length"]), dtype=np.int32)
        y = np.zeros((len(pairs[name]), manifest["target_length"]), dtype=np.int32)
        for i, (german, english) in enumerate(pairs[name]):
            source_ids = [source.get(w, UNK) for w in tokenize(german)] + [EOS]
            target_ids = [SOS] + [target.get(w, UNK) for w in tokenize(english)] + [EOS]
            if len(source_ids) > x.shape[1] or len(target_ids) > y.shape[1]:
                raise ValueError("A sequence exceeds the supplied padding length")
            x[i, :len(source_ids)], y[i, :len(target_ids)] = source_ids, target_ids
        x.setflags(write=False)
        y.setflags(write=False)
        splits[name] = (x, y)
    return TranslationData(splits, pairs, source, target, manifest, root)


def decode_tokens(tokens, vocabulary):
    """Return words through the first EOS, retaining visible UNK words."""
    inverse = {value: key for key, value in vocabulary.items()}
    result = []
    for token in tokens:
        token = int(token)
        if token == EOS:
            break
        if token not in (PAD, SOS):
            result.append(inverse.get(token, "[UNK]"))
    return result


def detokenize(tokens):
    """Join 13a tokens; applying BLEU's 13a tokenizer again is idempotent."""
    return " ".join(tokens)


def decode_text(tokens, vocabulary):
    return detokenize(decode_tokens(tokens, vocabulary))
