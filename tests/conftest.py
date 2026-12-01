import random

import pytest

from toy_transformer import train_numpy, train_scalar

TEXT = "the cat sat on the mat. the dog sat on the rug. the cat saw the dog."

SMALL = {"D_MODEL": 4, "D_K": 4, "N_BLOCKS": 2, "N_NEURONS": 5, "N_POSITIONS": 5, "BATCH_SIZE": 3}


class Setup:
    """A module with small settings, a model and training windows."""

    def __init__(self, module, text=TEXT, seed=1):
        self.module = module
        self.tokens = module.tokenize(text)
        module.VOCAB[:] = list(dict.fromkeys(self.tokens))
        random.seed(seed)
        self.model = module.create_model()
        self.parameters = module.collect_parameters(self.model)
        if module is train_numpy:
            self.windows = module.make_windows(module.to_ids(self.tokens))
        else:
            self.windows = module.make_windows(self.tokens)


def prepare(monkeypatch, module):
    """Small settings for one test, independent of the ones in the file."""
    for name, value in SMALL.items():
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(module, "VOCAB", [])
    return Setup(module)


@pytest.fixture
def scalar(monkeypatch):
    return prepare(monkeypatch, train_scalar)


@pytest.fixture
def numpy_version(monkeypatch):
    return prepare(monkeypatch, train_numpy)
