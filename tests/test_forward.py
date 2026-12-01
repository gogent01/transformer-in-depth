import pytest

from toy_transformer import forward


def run_model():
    X = forward.embed(forward.PROMPT)
    for block in forward.BLOCKS:
        X = forward.run_block(X, block)
    return X


def test_cat_sat_predicts_on(capsys):
    X = run_model()
    predictions = forward.next_token_probabilities(X[-1])
    assert max(predictions, key=lambda word: predictions[word][1]) == "on"
    assert predictions["on"][1] == pytest.approx(0.62, abs=0.005)


def test_final_vectors_match_the_walkthrough(capsys):
    expected = [[3.58, 0.47, 3.89], [6.46, 0.00, 2.25], [3.32, 3.32, 4.40]]
    for vector, values in zip(run_model(), expected):
        assert vector == pytest.approx(values, abs=0.006)
