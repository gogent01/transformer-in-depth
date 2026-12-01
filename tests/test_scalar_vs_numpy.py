"""With the same settings and seed, both versions must train identically."""

import random

import numpy as np
import pytest


def flatten(model, name):
    """The scalar model's numbers in the NumPy model's layout."""

    def grid(rows):
        return np.array([[getattr(v, name) for v in row] for row in rows])

    arrays = [grid(model["token_embedding"].values()), grid(model["position_embedding"])]
    for block in model["blocks"]:
        arrays += [grid(block[key]) for key in ("W_Q", "W_K", "W_V")]
        neurons = block["neurons"]
        arrays += [grid([n["looks_for"] for n in neurons]),
                   grid([n["bias"] for n in neurons])[:, 0],
                   grid([n["writes"] for n in neurons])]
        arrays += [grid([block[key]])[0] for key in ("attention_gamma", "mlp_gamma")]
    return arrays + [grid([model["final_gamma"]])[0], grid(model["unembedding"].values())]


def train(setup, steps):
    m = setup.module
    optimizer = m.Adam(setup.parameters, 0.01)
    random.seed(7)
    losses = []
    for _ in range(steps):
        batch = m.random_batch(setup.windows)
        losses.append(m.compute_gradients(setup.model, setup.parameters, batch))
        optimizer.step()
    return losses


def test_same_starting_weights(scalar, numpy_version):
    for a, p in zip(flatten(scalar.model, "data"), numpy_version.parameters, strict=True):
        assert np.array_equal(a, p.data)


def test_same_loss_and_gradients(scalar, numpy_version):
    batches = (scalar.windows[:3], numpy_version.windows[:3])
    losses = [s.module.compute_gradients(s.model, s.parameters, batch)
              for s, batch in zip((scalar, numpy_version), batches)]
    assert losses[0] == pytest.approx(losses[1], abs=1e-12)
    for a, p in zip(flatten(scalar.model, "grad"), numpy_version.parameters, strict=True):
        assert np.allclose(a, p.grad, atol=1e-12)


def test_same_training_run(scalar, numpy_version):
    assert train(scalar, 20) == pytest.approx(train(numpy_version, 20), abs=1e-10)
