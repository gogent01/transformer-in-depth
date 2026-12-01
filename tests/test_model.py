"""The causal mask, training, and saving and loading (NumPy version)."""

import random

import numpy as np
import pytest


def test_later_tokens_do_not_affect_earlier_predictions(numpy_version):
    m, ids = numpy_version.module, numpy_version.windows[:1, :-1]
    changed = ids.copy()
    changed[0, -1] = (changed[0, -1] + 1) % len(m.VOCAB)
    before, _ = m.forward(numpy_version.model, ids)
    after, _ = m.forward(numpy_version.model, changed)
    assert np.array_equal(before.data[0, :-1], after.data[0, :-1])
    assert not np.allclose(before.data[0, -1], after.data[0, -1])


def test_attention_weights_sum_to_one_and_hide_the_future(numpy_version):
    _, weights_per_block = numpy_version.module.forward(
        numpy_version.model, numpy_version.windows[:2, :-1])
    for weights in weights_per_block:
        assert np.allclose(weights.data.sum(axis=-1), 1)
        assert np.all(np.triu(weights.data[0], k=1) == 0)


def test_training_reduces_the_loss(numpy_version):
    s, m = numpy_version, numpy_version.module
    optimizer = m.Adam(s.parameters, 0.01)
    before = float(m.average_loss(s.model, s.windows).data)
    for _ in range(300):
        m.compute_gradients(s.model, s.parameters, m.random_batch(s.windows))
        optimizer.step()
    assert float(m.average_loss(s.model, s.windows).data) < before / 2


def test_save_and_load_round_trip(numpy_version, monkeypatch, tmp_path):
    s, m = numpy_version, numpy_version.module
    path = tmp_path / "model.npz"
    vocab = list(m.VOCAB)
    m.save_model(path, s.model)

    # Saved settings and vocabulary must win over whatever is set now.
    monkeypatch.setattr(m, "D_MODEL", 9)
    m.VOCAB[:] = ["other"]
    loaded = m.load_model(path)

    assert m.D_MODEL == 4
    assert m.VOCAB == vocab
    for p, q in zip(s.parameters, m.collect_parameters(loaded), strict=True):
        assert np.array_equal(p.data, q.data)


def test_load_rejects_a_different_structure(numpy_version, monkeypatch, tmp_path):
    s, m = numpy_version, numpy_version.module
    path = tmp_path / "model.npz"
    m.save_model(path, s.model)
    original = m.create_model
    monkeypatch.setattr(m, "create_model", lambda: original() | {"extra": m.ones(2)})
    with pytest.raises(ValueError, match="arrays"):
        m.load_model(path)


def test_generate_stops_at_end_marker(numpy_version, monkeypatch):
    m = numpy_version.module
    m.VOCAB[:] = ["a", ".", m.END]
    script = iter(["a", ".", m.END, "a"])

    def scripted(model, tokens):
        word = next(script)
        return np.array([1.0 if v == word else 0.0 for v in m.VOCAB])

    monkeypatch.setattr(m, "next_probabilities", scripted)
    tokens, steps = m.generate(None, ["a"], 10, 0.0, 0, 1.0)
    assert tokens == ["a", "a", "."]
    assert [token for token, _ in steps] == ["a", ".", m.END]


def test_prompt_is_scored_from_earlier_tokens(numpy_version):
    m, tokens = numpy_version.module, numpy_version.tokens[:3]
    steps = m.score_prompt(numpy_version.model, tokens)
    assert [token for token, _ in steps] == tokens[1:]
    assert np.array_equal(steps[0][1], m.next_probabilities(numpy_version.model, tokens[:1]))


def test_same_seed_same_sample(numpy_version):
    m, samples = numpy_version.module, []
    for _ in range(2):
        random.seed(3)
        samples.append(m.generate(numpy_version.model, ["the"], 12, 1.0, 0, 1.0)[0])
    assert samples[0] == samples[1]
