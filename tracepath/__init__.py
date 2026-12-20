"""Tracepath: a conversational GraphRAG assistant for on-call engineers."""
import json
import os

from .conversation import Assistant

__all__ = ["Assistant", "load_json", "DATA_DIR"]
__version__ = "1.0.0"

DATA_DIR = os.environ.get("TRACEPATH_DATA", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))


def load_json(name, data_dir=None):
    with open(os.path.join(data_dir or DATA_DIR, name), encoding="utf-8") as f:
        return json.load(f)
