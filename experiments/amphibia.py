"""
Experiments on data/amphibia.txt. Writes results/amphibia.md.

  uv run python experiments/amphibia.py

1. How much of the text's end is new, compared with the rest?
2. Does training help on text the model has not seen?
3. What does a model trained on the whole text generate, and how much of it is
   copied from the text?

Uses the functions of train_numpy.py with the settings given here.
"""

import math
import os

# One thread per process: the arrays are small, and runs go in parallel.
for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

from toy_transformer import train_numpy as t

ROOT = Path(__file__).resolve().parent.parent
TEXT = (ROOT / "data" / "amphibia.txt").read_text(encoding="utf-8")
RESULTS = ROOT / "results" / "amphibia.md"

HELD_OUT = 0.1          # the last part of the text
SEEDS = [1, 2, 3]
CHECKPOINTS = [0, 25, 50, 100, 200, 400, 800, 1600, 3000, 6000]

MODELS = {
    "small":  {"D": 8, "blocks": 2, "neurons": 16, "batch": 8, "lr": 0.003, "steps": 6000},
    "medium": {"D": 24, "blocks": 4, "neurons": 16, "batch": 4, "lr": 0.01, "steps": 6000},
    "large":  {"D": 64, "blocks": 4, "neurons": 128, "batch": 8, "lr": 0.003, "steps": 3000},
}
CONTEXT = 32

# For generation: the medium model, trained on the whole text with end markers.
GENERATION_STEPS = 3000
PROMPTS = [
    "Frogs do not have", "Tadpoles do not have", "Salamanders have",
    "Most amphibians", "The skin of", "Newts are", "Frogs eat", "Caecilians eat",
]
SAMPLES = [(0.0, 1), (0.8, 1), (0.8, 2), (0.8, 3)]  # (temperature, seed)


def configure(model, tokens):
    t.D_MODEL = t.D_K = model["D"]
    t.N_BLOCKS = model["blocks"]
    t.N_NEURONS = model["neurons"]
    t.N_POSITIONS = CONTEXT
    t.BATCH_SIZE = model["batch"]
    t.VOCAB[:] = list(dict.fromkeys(tokens))


def loss_on(model, windows):
    losses = [float(t.average_loss(model, windows[i:i + 64]).data) * len(windows[i:i + 64])
              for i in range(0, len(windows), 64)]
    return sum(losses) / len(windows)


# ----------------------------------------------------------------------------
# 1. Statistics
# ----------------------------------------------------------------------------

def statistics(tokens):
    counts = Counter(tokens)
    n = int(len(tokens) * (1 - HELD_OUT))
    seen = set(tokens[:n])
    pairs = set(pairwise(tokens[:n]))
    new_pairs = list(pairwise(tokens[n - 1:]))

    # Baseline: always predict words by their frequency in the training part.
    training = Counter(tokens[:n])
    baseline = -np.mean([math.log((training[x] + 1) / (n + len(counts))) for x in tokens[n:]])
    return {
        "tokens": len(tokens),
        "distinct": len(counts),
        "once": sum(c == 1 for c in counts.values()) / len(counts),
        "new_words": np.mean([x not in seen for x in tokens[n:]]),
        "new_pairs": np.mean([p not in pairs for p in new_pairs]),
        "baseline": baseline,
        "uniform": math.log(len(counts)),
    }


# ----------------------------------------------------------------------------
# 2. Seen and unseen text
# ----------------------------------------------------------------------------

def held_out_run(job):
    name, seed = job
    settings = MODELS[name]
    tokens = t.tokenize(TEXT)
    configure(settings, tokens)
    ids = t.to_ids(tokens)
    n = int(len(ids) * (1 - HELD_OUT))
    train_windows, unseen_windows = t.make_windows(ids[:n]), t.make_windows(ids[n:])
    sample = train_windows[np.random.default_rng(0).choice(len(train_windows), 256, replace=False)]

    random.seed(seed)
    model = t.create_model()
    parameters = t.collect_parameters(model)
    optimizer = t.Adam(parameters, settings["lr"])
    losses = {}
    for step in range(settings["steps"] + 1):
        if step in CHECKPOINTS:
            losses[step] = (loss_on(model, sample), loss_on(model, unseen_windows))
        t.compute_gradients(model, parameters, t.random_batch(train_windows))
        optimizer.step()
    return name, seed, t.count_numbers(parameters), losses


# ----------------------------------------------------------------------------
# 3. Generation
# ----------------------------------------------------------------------------

def four_word_sequences(tokens):
    return {tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)}


def copied_share(prompt, tokens, training_sequences):
    """Share of 4-word sequences ending in a generated word that are in the text."""
    ends = range(max(len(prompt), 3), len(tokens))
    sequences = [tuple(tokens[i - 3:i + 1]) for i in ends]
    if not sequences:
        return None
    return sum(s in training_sequences for s in sequences) / len(sequences)


def generation_run(seed):
    settings = MODELS["medium"]
    tokens = t.add_end_markers(t.tokenize(TEXT))
    configure(settings, tokens)
    windows = t.make_windows(t.to_ids(tokens))
    random.seed(seed)
    model = t.create_model()
    parameters = t.collect_parameters(model)
    optimizer = t.Adam(parameters, settings["lr"])
    for _ in range(GENERATION_STEPS):
        t.compute_gradients(model, parameters, t.random_batch(windows))
        optimizer.step()

    known = four_word_sequences([x for x in tokens if x != t.END])
    rows = []
    for prompt in PROMPTS:
        prompt_tokens = t.tokenize(prompt)
        for temperature, sample_seed in SAMPLES:
            random.seed(sample_seed)
            generated, steps = t.generate(model, prompt_tokens, 40, temperature, 0, 1.0)
            rows.append({
                "prompt": prompt, "temperature": temperature, "seed": sample_seed,
                "in_text": f" {' '.join(prompt_tokens)} " in f" {' '.join(tokens)} ",
                "text": t.detokenize(generated),
                "ended": steps[-1][0] == t.END,
                "copied": copied_share(prompt_tokens, generated, known),
            })
    return seed, loss_on(model, windows), rows


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def average(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def report(stats, runs, generations):
    lines = ["# Results: amphibia.txt", "",
             ("Generated by `experiments/amphibia.py`. Losses are averages over seeds "
              f"{', '.join(map(str, SEEDS))}, with the lowest and highest in brackets."), "",
             "## 1. The text", "",
             "| | |", "|---|---|",
             f"| Tokens | {stats['tokens']:,} |",
             f"| Distinct | {stats['distinct']} |",
             f"| Distinct words that occur once | {stats['once']:.1%} |",
             f"| Words in the last {HELD_OUT:.0%} not in the rest | {stats['new_words']:.1%} |",
             f"| Word pairs in the last {HELD_OUT:.0%} not in the rest | {stats['new_pairs']:.1%} |",
             f"| Loss of guessing uniformly | {stats['uniform']:.2f} |",
             f"| Loss of word frequencies on the last {HELD_OUT:.0%} | {stats['baseline']:.2f} |",
             "", "## 2. Seen and unseen text", "",
             (f"Trained on the first {1 - HELD_OUT:.0%}, no end markers, context {CONTEXT}. "
              "The unseen text is the last part."), ""]
    for name, settings in MODELS.items():
        mine = [r for r in runs if r[0] == name]
        lines += [f"### {name.capitalize()}: {mine[0][2]:,} parameters", "",
                  (f"`D_MODEL = D_K = {settings['D']}`, {settings['blocks']} blocks, "
                   f"{settings['neurons']} neurons, batch {settings['batch']}, "
                   f"learning rate {settings['lr']}"), "",
                  "| Step | Seen | Unseen |", "|---|---|---|"]
        for step in [s for s in CHECKPOINTS if s in mine[0][3]]:
            cells = []
            for part in (0, 1):
                values = [r[3][step][part] for r in mine]
                cells.append(f"{average(values):.2f} ({min(values):.2f}-{max(values):.2f})")
            lines.append(f"| {step} | {cells[0]} | {cells[1]} |")
        best = [min((losses[1], step) for step, losses in r[3].items()) for r in mine]
        lines += ["", "Lowest unseen loss, by seed: "
                  + ", ".join(f"{value:.2f} at step {step}" for value, step in best), ""]

    lines += ["## 3. Generation", "",
              ("The medium model, trained on the whole text with end markers for "
               f"{GENERATION_STEPS:,} steps, {len(SEEDS)} training seeds. "
               "*Copied*: share of four-word sequences ending in a generated word that "
               "appear in the text."), "",
              "Loss on its own training text, by training seed: "
              + ", ".join(f"{loss:.2f}" for _, loss, _ in generations), ""]
    everything = [row for _, _, rows in generations for row in rows]
    lines += ["| | Outputs | Stopped by itself | Copied |", "|---|---|---|---|"]
    for label, keep in [
        ("Temperature 0", lambda r: r["temperature"] == 0),
        ("Temperature 0.8", lambda r: r["temperature"] > 0),
        ("Prompt occurs in the text", lambda r: r["in_text"]),
        ("Prompt does not occur in the text", lambda r: not r["in_text"]),
    ]:
        rows = [r for r in everything if keep(r)]
        if rows:
            lines.append(f"| {label} | {len(rows)} | {average([r['ended'] for r in rows]):.0%} "
                         f"| {average([r['copied'] for r in rows]):.0%} |")
    lines += ["", f"### Outputs of training seed {generations[0][0]}", ""]
    for prompt in PROMPTS:
        rows = [r for r in generations[0][2] if r["prompt"] == prompt]
        lines.append(f"**{prompt}** ({'in' if rows[0]['in_text'] else 'not in'} the text)")
        lines.append("")
        for r in rows:
            copied = "n/a" if r["copied"] is None else f"{r['copied']:.0%}"
            how = "T = 0" if r["temperature"] == 0 else f"T = {r['temperature']}, seed {r['seed']}"
            lines.append(f"- {how}, copied {copied}: {r['text']}")
        lines.append("")
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text("\n".join(lines), encoding="utf-8")


def main():
    tokens = t.tokenize(TEXT)
    unknown = {w for p in PROMPTS for w in t.tokenize(p)} - set(tokens)
    if unknown:
        raise SystemExit(f"prompt words not in the text: {unknown}")
    with ProcessPoolExecutor() as pool:
        jobs = [(name, seed) for name in MODELS for seed in SEEDS]
        runs = pool.map(held_out_run, jobs)
        generations = pool.map(generation_run, SEEDS)
        report(statistics(tokens), list(runs), list(generations))
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
