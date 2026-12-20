import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tracepath import Assistant, load_json  # noqa: E402


@pytest.fixture(scope="session")
def graph():
    return load_json("graph.json")


@pytest.fixture
def assistant(graph):
    return Assistant(graph)
