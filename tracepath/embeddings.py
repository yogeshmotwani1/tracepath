"""Sentence embeddings and vector search.

MiniLMEmbedder runs the open all-MiniLM-L6-v2 model (quantised ONNX, 384 dimensions) with
onnxruntime, using a small pure-Python WordPiece tokenizer that reads the model's
tokenizer.json.

VectorIndex is pure Python (no numpy), so it also runs in the browser with Pyodide, where
the page computes the question's embedding with transformers.js and the same model files.
"""
import json
import math
import os
import unicodedata

MODEL_DIR = os.environ.get("TRACEPATH_MODEL_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "minilm"))


# ---- tokenizer ------------------------------------------------------------------------
class WordPieceTokenizer:
    """BERT uncased tokenisation: clean, lowercase, strip accents, split on whitespace and
    punctuation, then greedy longest-match WordPiece with '##' continuations."""

    def __init__(self, tokenizer_json, max_length=256):
        with open(tokenizer_json, encoding="utf-8") as f:
            spec = json.load(f)
        self.vocab = spec["model"]["vocab"]
        self.unk = self.vocab[spec["model"].get("unk_token", "[UNK]")]
        self.cls, self.sep = self.vocab["[CLS]"], self.vocab["[SEP]"]
        self.max_chars = spec["model"].get("max_input_chars_per_word", 100)
        self.max_length = max_length

    @staticmethod
    def _is_punct(ch):
        cp = ord(ch)
        if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
            return True
        return unicodedata.category(ch).startswith("P")

    def _basic(self, text):
        out = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or unicodedata.category(ch) in ("Cc", "Cf") and ch not in "\t\n\r":
                continue
            out.append(" " if ch.isspace() else ch)
        text = unicodedata.normalize("NFD", "".join(out).lower())
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        words = []
        for word in text.split():
            current = ""
            for ch in word:
                if self._is_punct(ch):
                    if current:
                        words.append(current)
                        current = ""
                    words.append(ch)
                else:
                    current += ch
            if current:
                words.append(current)
        return words

    def _wordpiece(self, word):
        if len(word) > self.max_chars:
            return [self.unk]
        ids, start = [], 0
        while start < len(word):
            end, found = len(word), None
            while start < end:
                piece = word[start:end] if start == 0 else "##" + word[start:end]
                if piece in self.vocab:
                    found = self.vocab[piece]
                    break
                end -= 1
            if found is None:
                return [self.unk]
            ids.append(found)
            start = end
        return ids

    def encode(self, text):
        ids = []
        for word in self._basic(text):
            ids.extend(self._wordpiece(word))
        return [self.cls] + ids[: self.max_length - 2] + [self.sep]


# ---- embedders ------------------------------------------------------------------------
class MiniLMEmbedder:
    name = "all-MiniLM-L6-v2"
    dimensions = 384

    def __init__(self, model_dir=MODEL_DIR):
        import numpy as np          # server-side only
        import onnxruntime as ort
        self.np = np
        self.tokenizer = WordPieceTokenizer(os.path.join(model_dir, "tokenizer.json"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(os.path.join(model_dir, "onnx", "model_quantized.onnx")
                                            if os.path.exists(os.path.join(model_dir, "onnx"))
                                            else os.path.join(model_dir, "model_quantized.onnx"), opts)

    def embed(self, texts):
        # One text per run: the quantised model picks activation scales per batch, so batching
        # would make a text's vector depend on its neighbours. Single runs are deterministic and
        # match the browser, which embeds one question at a time.
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text):
        np = self.np
        ids = np.array([self.tokenizer.encode(text)], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                         "token_type_ids": np.zeros_like(ids)})[0][0]
        mean = hidden.mean(axis=0)
        return (mean / np.linalg.norm(mean)).tolist()


def make_embedder():
    if os.environ.get("TRACEPATH_EMBEDDINGS", "minilm") == "none":
        return None
    return MiniLMEmbedder()


# ---- vector index ----------------------------------------------------------------------
def _normalise(v):
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class VectorIndex:
    def __init__(self, vectors=None):
        self.vectors = {}  # doc id -> unit vector
        for doc_id, vec in (vectors or {}).items():
            self.add(doc_id, vec)

    def add(self, doc_id, vec):
        self.vectors[doc_id] = _normalise(vec)

    def search(self, query_vec, ids=None):
        dims = len(next(iter(self.vectors.values()))) if self.vectors else len(query_vec)
        if len(query_vec) != dims:
            raise ValueError(f"query has {len(query_vec)} dimensions, index has {dims}: "
                             "embed documents and questions with the same model")
        q = _normalise(query_vec)
        scored = []
        for doc_id in ids if ids is not None else self.vectors:
            v = self.vectors.get(doc_id)
            if v is not None:
                scored.append((doc_id, sum(a * b for a, b in zip(q, v))))
        scored.sort(key=lambda s: (-s[1], s[0]))
        return scored

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["vectors"]), data["model"]

    def dump(self, path, model):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"model": model, "dimensions": len(next(iter(self.vectors.values()))),
                       "vectors": {k: [round(x, 5) for x in v] for k, v in self.vectors.items()}}, f)
