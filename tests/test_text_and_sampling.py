import random
from collections import Counter

import numpy as np
import pytest

from toy_transformer import train_numpy, train_scalar

BOTH = pytest.mark.parametrize("module", [train_scalar, train_numpy])


@BOTH
def test_tokenize_and_detokenize(module):
    tokens = module.tokenize("I don't know, she said!")
    assert tokens == ["i", "don't", "know", ",", "she", "said", "!"]
    assert module.detokenize(tokens) == "i don't know, she said!"


@BOTH
def test_end_markers(module):
    tokens = module.add_end_markers(module.tokenize("wait... really?! yes. ok"))
    assert tokens == ["wait", ".", ".", ".", "<end>", "really", "?", "!", "<end>",
                      "yes", ".", "<end>", "ok"]


def test_windows(monkeypatch):
    monkeypatch.setattr(train_numpy, "N_POSITIONS", 2)
    windows = train_numpy.make_windows(np.array([5, 6, 7, 8]))
    assert windows.tolist() == [[5, 6, 7], [6, 7, 8]]


# project 0.407, customer's 0.295, other 0.167, shorter 0.106, through 0.025
WORDS = ["through", "project", "shorter", "customer's", "other"]
PROBS = np.array([0.025, 0.407, 0.106, 0.295, 0.167])


@pytest.mark.parametrize("top_k, top_p, expected", [
    (0, 1.0, {"through", "project", "shorter", "customer's", "other"}),
    (3, 1.0, {"project", "customer's", "other"}),
    (99, 1.0, {"through", "project", "shorter", "customer's", "other"}),
    (0, 0.3, {"project"}),
    (0, 0.8, {"project", "customer's", "other"}),
    (2, 0.99, {"project", "customer's"}),
])
def test_allowed_tokens(top_k, top_p, expected):
    allowed = train_numpy.allowed_tokens(PROBS, top_k, top_p)
    assert {word for word, ok in zip(WORDS, allowed) if ok} == expected


def sample(monkeypatch, temperature, top_k, n=4000):
    monkeypatch.setattr(train_numpy, "VOCAB", WORDS)
    random.seed(0)
    return Counter(train_numpy.choose_token(PROBS, temperature, top_k, 1.0) for _ in range(n))


def test_temperature_zero_is_greedy(monkeypatch):
    assert sample(monkeypatch, 0, 0) == {"project": 4000}


def test_temperature_sharpens(monkeypatch):
    share = PROBS ** (1 / 0.8)
    share /= share.sum()
    counts = sample(monkeypatch, 0.8, 0)
    assert counts["project"] / 4000 == pytest.approx(share[1], abs=0.03)
    assert counts["project"] / 4000 > PROBS[1]


def test_top_k_excludes_unlikely_tokens(monkeypatch):
    assert set(sample(monkeypatch, 0.8, 3)) == {"project", "customer's", "other"}
