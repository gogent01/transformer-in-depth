# Transformer in depth

Small decoder-only transformers (the GPT kind), built step by step in readable
Python to understand how they work. See
[summary.md](summary.md) for a complete description of transformer architecture and  results of various experiments on it.

## Setup

Needs [uv](https://docs.astral.sh/uv/):

```
uv sync
```

## The four stages

| Script | What it shows | Runs on |
|---|---|---|
| `forward.py` | One forward pass with hand-picked weights: "the cat sat" → "on" | plain Python |
| `train_sentences.py` | Training from random weights, with a tiny autograd: two sentences | plain Python |
| `train_scalar.py` | A paragraph: tokenizing, context windows, generation, end markers | plain Python |
| `train_numpy.py` | The same model as whole arrays, plus saving, logprobs, top-k and top-p | NumPy |

```
uv run python -m toy_transformer.forward
uv run python -m toy_transformer.train_sentences
uv run python -m toy_transformer.train_scalar --steps 100        # slow
uv run python -m toy_transformer.train_numpy --end-markers --steps 1500
```

Model sizes are constants at the top of each script, `--help` lists the options. Each script is self-sufficient.

## Training, saving and trying prompts

```
uv run python -m toy_transformer.train_numpy --text data/amphibia.txt \
    --end-markers --steps 3000 --save models/amphibia.npz

uv run python -m toy_transformer.train_numpy --load models/amphibia.npz       # asks for prompts
uv run python -m toy_transformer.train_numpy --load models/amphibia.npz \
    --prompt "Tadpoles do not have" --temperature 0.8 --top-p 0.9 --logprobs 3
```

- The default seed is 1, so repeated runs give the same output. Change it with `--seed`.
- `--save` overwrites an existing file. Saved models are not tracked by git.
- Prompts can only use words from the training text.

## Data

The texts in [data/](data/README.md) come from different sources with their own
terms. In particular, `amphibia.txt` is from Simple English Wikipedia (CC BY-SA 4.0).

## Experiments

`experiments/amphibia.py` measures overfitting and generation on the amphibian
text, and writes [results/amphibia.md](results/amphibia.md). It takes about half
a minute on a 14-core machine:

```
uv run python experiments/amphibia.py
```

## Exercises

[exercises/model_sizes.md](exercises/model_sizes.md) explains how to calculate a
model's parameters, memory and compute from its settings. Answers are in
[exercises/model_sizes_answers.md](exercises/model_sizes_answers.md).

## Tests

```
uv run pytest
uv run ruff check
```

The tests compare backpropagation with numerical gradients, and check that the scalar
and NumPy versions train identically.
