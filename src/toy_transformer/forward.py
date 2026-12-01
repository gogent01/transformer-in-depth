"""
A toy transformer: 3 input tokens, 3-dimensional embeddings, 2 blocks, 1 head.

The weights are hand-picked (not trained) so that the steps are readable.
The vector dimensions roughly mean [noun, verb, function word].

Conventions:
  - a vector is a list of 3 numbers, a matrix is a list of rows
  - X holds one row per token: X[0] = "the", X[1] = "cat", X[2] = "sat"

Simplifications: W_O is the identity, the RMSNorm gain is 1, only the MLP
neurons have biases, and there is no KV cache.
"""

import math

# ----------------------------------------------------------------------------
# Parameters (a real model learns these)
# ----------------------------------------------------------------------------

PROMPT = ["the", "cat", "sat"]
D_K = 3  # size of the Q and K vectors

TOKEN_EMBEDDING = {
    #       noun verb func
    "the": [0,   0,   1],
    "cat": [2,   0,   0],
    "sat": [0,   2,   0],
}

POSITION_EMBEDDING = [
    [0, 0, 0.0],
    [0, 0, 0.1],
    [0, 0, 0.2],
]

IDENTITY = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
]

# W_Q, W_K, W_V: row = input dimension, column = output dimension.
# Each MLP neuron: "if <looks_for> . x + bias > 0, add <writes> in proportion".
BLOCKS = [
    {   # Block 1
        "W_Q": [
            [0, 0, 2],   # nouns look for function words
            [2, 0, 0],   # verbs look for nouns
            [0, 0, 1],   # function words look for function words
        ],
        "W_K": IDENTITY,
        "W_V": IDENTITY,
        "neurons": [
            {"looks_for": [1,  0,  1 ], "bias": -1, "writes": [1, 0, 0  ]},
            {"looks_for": [1,  1,  0 ], "bias": -1, "writes": [0, 0, 1  ]},
            {"looks_for": [0,  1, -1 ], "bias": -1, "writes": [0, 1, 0  ]},
            {"looks_for": [0, -1,  1 ], "bias":  0, "writes": [0, 0, 0.5]},
        ],
    },
    {   # Block 2
        "W_Q": [
            [0, 0, 1],
            [2, 0, 0],
            [0, 0, 1],
        ],
        "W_K": IDENTITY,
        "W_V": [         # swaps the noun and function dimensions
            [0, 0, 1],
            [0, 1, 0],
            [1, 0, 0],
        ],
        "neurons": [
            {"looks_for": [1, -1, 0], "bias":  0, "writes": [1,   0, -1]},
            {"looks_for": [0,  1, 1], "bias": -1, "writes": [0,   1,  1]},
            {"looks_for": [1,  1, 1], "bias": -2, "writes": [0,   0,  1]},
            {"looks_for": [0,  0, 1], "bias": -1, "writes": [0.5, 0,  0]},
        ],
    },
]

# One column of W_U per vocabulary word.
UNEMBEDDING = {
    "the": [-1.0, -0.5, 1.0],
    "cat": [-1.0, -1.0, 2.5],
    "sat": [ 2.0, -1.0, 0.0],
    "on":  [ 0.0,  1.5, 1.0],
    "mat": [-0.5,  0.5, 0.0],
}

# ----------------------------------------------------------------------------
# Math helpers
# ----------------------------------------------------------------------------

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def add(a, b):
    return [x + y for x, y in zip(a, b)]

def scale(vector, factor):
    return [factor * x for x in vector]

def times_matrix(vector, matrix):
    """Row vector times matrix."""
    columns = zip(*matrix)
    return [dot(vector, column) for column in columns]

def relu(x):
    return max(0, x)

def softmax(scores):
    exps = [math.exp(s) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]

def rms_norm(vector):
    rms = math.sqrt(dot(vector, vector) / len(vector))
    return scale(vector, 1 / rms)

# ----------------------------------------------------------------------------
# Printing helpers
# ----------------------------------------------------------------------------

def fmt(vector):
    # "+ 0.0" after rounding turns -0.0 into 0.0
    return "[" + ", ".join(f"{round(x, 2) + 0.0:5.2f}" for x in vector) + "]"

def show_rows(title, rows):
    print(f"\n{title}")
    for token, row in zip(PROMPT, rows):
        print(f"  {token}  {fmt(row)}")

def show_heading(text):
    print(f"\n{'=' * 60}\n{text}\n{'=' * 60}")

# ----------------------------------------------------------------------------
# The transformer
# ----------------------------------------------------------------------------

def embed(tokens):
    return [add(TOKEN_EMBEDDING[token], POSITION_EMBEDDING[position])
            for position, token in enumerate(tokens)]

def attention(X, block):
    """Tokens exchange information. Returns one output vector per token."""
    Q = [times_matrix(x, block["W_Q"]) for x in X]
    K = [times_matrix(x, block["W_K"]) for x in X]
    V = [times_matrix(x, block["W_V"]) for x in X]
    show_rows("Q", Q)
    show_rows("K", K)
    show_rows("V", V)

    all_scores, all_weights, outputs = [], [], []
    for i in range(len(X)):
        visible = range(i + 1)  # causal mask: only this token and earlier ones

        scores = [dot(Q[i], K[j]) / math.sqrt(D_K) for j in visible]
        weights = softmax(scores)

        output = [0, 0, 0]
        for j in visible:
            output = add(output, scale(V[j], weights[j]))

        all_scores.append(scores)
        all_weights.append(weights)
        outputs.append(output)

    show_rows("Scores  (columns: the, cat, sat)", all_scores)
    show_rows("Weights (columns: the, cat, sat)", all_weights)
    show_rows("Attention output", outputs)
    return outputs

def mlp(x, block):
    """Processes one token on its own. Returns (activations, output)."""
    activations = [relu(dot(neuron["looks_for"], x) + neuron["bias"])
                   for neuron in block["neurons"]]

    output = [0, 0, 0]
    for activation, neuron in zip(activations, block["neurons"]):
        output = add(output, scale(neuron["writes"], activation))
    return activations, output

def run_block(X, block):
    # x = x + Attention(Norm(x))
    normed = [rms_norm(x) for x in X]
    show_rows("Norm(X), input to attention", normed)
    X = [add(x, out) for x, out in zip(X, attention(normed, block))]
    show_rows("X after attention + residual", X)

    # x = x + MLP(Norm(x))
    normed = [rms_norm(x) for x in X]
    show_rows("Norm(X), input to MLP", normed)
    results = [mlp(x, block) for x in normed]
    show_rows("MLP neuron activations (after ReLU)", [a for a, _ in results])
    show_rows("MLP output", [out for _, out in results])
    X = [add(x, out) for x, (_, out) in zip(X, results)]
    show_rows("X after MLP + residual", X)
    return X

def next_token_probabilities(x):
    """Turns one position's final vector into {word: (logit, probability)}."""
    normed = rms_norm(x)
    words = list(UNEMBEDDING)
    logits = [dot(normed, UNEMBEDDING[word]) for word in words]
    return dict(zip(words, zip(logits, softmax(logits))))

def main():
    show_heading("EMBEDDING")
    X = embed(PROMPT)
    show_rows("X = token embedding + position", X)

    for number, block in enumerate(BLOCKS, start=1):
        show_heading(f"BLOCK {number}")
        X = run_block(X, block)

    show_heading("OUTPUT")
    for i in range(len(PROMPT)):
        print(f"\nWhat follows \"{' '.join(PROMPT[:i + 1])}\"?")
        for word, (logit, prob) in next_token_probabilities(X[i]).items():
            print(f"  {word:4} logit {logit:5.2f}   prob {prob:.2f}  {'#' * round(prob * 40)}")

    # Generation uses only the last position.
    predictions = next_token_probabilities(X[-1])
    best = max(predictions, key=lambda word: predictions[word][1])
    print(f"\nPrediction: {' '.join(PROMPT)} -> {best}")

if __name__ == "__main__":
    main()
