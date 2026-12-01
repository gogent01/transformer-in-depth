"""Backpropagation must agree with nudging each parameter."""

import random

import numpy as np
import pytest

from toy_transformer import train_sentences

NUDGE = 1e-5


def nudge_number(loss, p):
    """For a scalar Value."""
    original = p.data
    p.data = original + NUDGE
    up = loss()
    p.data = original - NUDGE
    down = loss()
    p.data = original
    return (up - down) / (2 * NUDGE)


def nudge_element(loss, p, index):
    """For one element of a Tensor."""
    original = p.data[index]
    p.data[index] = original + NUDGE
    up = loss()
    p.data[index] = original - NUDGE
    down = loss()
    p.data[index] = original
    return (up - down) / (2 * NUDGE)


def check_scalar(parameters, loss, compute_gradients):
    compute_gradients()
    for p in random.Random(0).sample(parameters, 60):
        assert p.grad == pytest.approx(nudge_number(loss, p), abs=1e-7)


def test_sentences_gradients(monkeypatch):
    m = train_sentences
    for name, value in {"D_MODEL": 4, "D_K": 4, "N_NEURONS": 4}.items():
        monkeypatch.setattr(m, name, value)
    random.seed(1)
    model = m.create_model()
    parameters = m.collect_parameters(model)
    check_scalar(parameters, lambda: m.average_loss(model).data,
                 lambda: m.compute_gradients(model, parameters))


def test_scalar_gradients(scalar):
    m, batch = scalar.module, scalar.windows[:2]
    check_scalar(scalar.parameters, lambda: m.average_loss(scalar.model, batch).data,
                 lambda: m.compute_gradients(scalar.model, scalar.parameters, batch))


def test_numpy_gradients(numpy_version):
    s = numpy_version
    batch = s.windows[:3]
    s.module.compute_gradients(s.model, s.parameters, batch)

    def loss():
        return float(s.module.average_loss(s.model, batch).data)

    for p in s.parameters:
        for index in np.ndindex(p.data.shape):
            assert p.grad[index] == pytest.approx(nudge_element(loss, p, index), abs=1e-7)


def test_undo_broadcast():
    from toy_transformer.train_numpy import undo_broadcast

    grad = np.ones((2, 3, 4))
    assert undo_broadcast(grad, (4,)).tolist() == [6, 6, 6, 6]
    assert undo_broadcast(grad, (2, 3, 1)).shape == (2, 3, 1)
    assert undo_broadcast(grad, (2, 3, 4)) is grad
