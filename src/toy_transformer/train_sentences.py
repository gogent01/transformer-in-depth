"""
Trains a toy decoder-only transformer from scratch, in plain Python.

Same architecture as forward.py (see the settings below for the sizes), but the
weights start random and are learned.

Usage:
  python -m toy_transformer.train_sentences                      train with Adam
  python -m toy_transformer.train_sentences --optimizer sgd      train with plain gradient descent
  python -m toy_transformer.train_sentences --check-gradients    compare backprop with nudging
  Other options: --steps N  --lr X  --seed N
"""

import argparse
import math
import random

SENTENCES = [
    "the cat sat on the mat".split(),
    "the dog sat on the rug".split(),
]
VOCAB = list(dict.fromkeys([token for s in SENTENCES for token in s]))

D_MODEL = 10       # embedding size
D_K = 10           # size of the Q and K vectors
N_BLOCKS = 2
N_NEURONS = 10     # MLP neurons per block
N_POSITIONS = 5   # each sentence gives 5 (input -> next token) pairs

# ----------------------------------------------------------------------------
# Autograd: numbers that remember how they were computed
# ----------------------------------------------------------------------------

class Value:
    """A number, plus d(loss)/d(number) once loss.backward() has run."""

    created = 0  # counter: a result is always created after its inputs

    def __init__(self, data, inputs=(), local_grads=()):
        self.data = data
        self.grad = 0.0
        self.inputs = inputs            # Values this one was computed from
        self.local_grads = local_grads  # d(this)/d(input), one per input
        Value.created += 1
        self.order = Value.created

    # Each operation records the result and its derivative w.r.t. each input.
    def __add__(self, other):
        other = as_value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = as_value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, n):  # n is a plain number
        return Value(self.data ** n, (self,), (n * self.data ** (n - 1),))

    def exp(self):
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self):
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def relu(self):
        return Value(max(0.0, self.data), (self,), (1.0 if self.data > 0 else 0.0,))

    # Everything else is built from the operations above.
    __radd__ = __add__
    __rmul__ = __mul__
    def __neg__(self):             return self * -1
    def __sub__(self, other):      return self + (-as_value(other))
    def __truediv__(self, other):  return self * as_value(other) ** -1

    def backward(self):
        """Chain rule, from this value (the loss) back to every input."""
        # Find everything the loss depends on.
        seen, to_visit = {self}, [self]
        while to_visit:
            for v in to_visit.pop().inputs:
                if v not in seen:
                    seen.add(v)
                    to_visit.append(v)

        # Newest first, so a value's gradient is complete before it is used.
        self.grad = 1.0
        for v in sorted(seen, key=lambda v: v.order, reverse=True):
            for inp, local_grad in zip(v.inputs, v.local_grads):
                inp.grad += local_grad * v.grad

def as_value(x):
    return x if isinstance(x, Value) else Value(x)

# ----------------------------------------------------------------------------
# Math helpers (they work on lists of Values)
# ----------------------------------------------------------------------------

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def add(a, b):
    return [x + y for x, y in zip(a, b)]

def scale(vector, factor):
    return [x * factor for x in vector]

def times_matrix(vector, matrix):
    return [dot(vector, column) for column in zip(*matrix)]

def softmax(scores):
    # Subtracting the largest score changes nothing but avoids overflow.
    largest = max(s.data for s in scores)
    exps = [(s - largest).exp() for s in scores]
    total = sum(exps)
    return [e / total for e in exps]

def rms_norm(vector, gamma):
    rms = (dot(vector, vector) / len(vector) + 1e-8) ** 0.5
    return [g * x / rms for g, x in zip(gamma, vector)]

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------

def random_vector(size):
    return [Value(random.gauss(0, 0.5)) for _ in range(size)]

def random_matrix(rows, columns):
    return [random_vector(columns) for _ in range(rows)]

def ones(size):
    return [Value(1.0) for _ in range(size)]

def create_model():
    return {
        "token_embedding": {word: random_vector(D_MODEL) for word in VOCAB},
        "position_embedding": random_matrix(N_POSITIONS, D_MODEL),
        "blocks": [
            {
                "W_Q": random_matrix(D_MODEL, D_K),
                "W_K": random_matrix(D_MODEL, D_K),
                "W_V": random_matrix(D_MODEL, D_MODEL),
                "neurons": [
                    {
                        "looks_for": random_vector(D_MODEL),
                        "bias": random_vector(1),
                        "writes": random_vector(D_MODEL),
                    }
                    for _ in range(N_NEURONS)
                ],
                "attention_gamma": ones(D_MODEL),
                "mlp_gamma": ones(D_MODEL),
            }
            for _ in range(N_BLOCKS)
        ],
        "final_gamma": ones(D_MODEL),
        "unembedding": {word: random_vector(D_MODEL) for word in VOCAB},
    }

def collect_parameters(part):
    """All trainable Values inside nested dicts and lists."""
    if isinstance(part, Value):
        return [part]
    children = part.values() if isinstance(part, dict) else part
    return [p for child in children for p in collect_parameters(child)]

# ----------------------------------------------------------------------------
# The transformer (forward pass)
# ----------------------------------------------------------------------------

def attention(X, block):
    """Returns (one output vector per token, attention weights)."""
    Q = [times_matrix(x, block["W_Q"]) for x in X]
    K = [times_matrix(x, block["W_K"]) for x in X]
    V = [times_matrix(x, block["W_V"]) for x in X]

    outputs, all_weights = [], []
    for i in range(len(X)):
        visible = range(i + 1)  # causal mask
        scores = [dot(Q[i], K[j]) * (1 / math.sqrt(D_K)) for j in visible]
        weights = softmax(scores)

        output = [0] * D_MODEL
        for j in visible:
            output = add(output, scale(V[j], weights[j]))
        outputs.append(output)
        all_weights.append(weights)
    return outputs, all_weights

def mlp(x, block):
    output = [0] * D_MODEL
    for neuron in block["neurons"]:
        activation = (dot(neuron["looks_for"], x) + neuron["bias"][0]).relu()
        output = add(output, scale(neuron["writes"], activation))
    return output

def forward(model, tokens):
    """Returns (next-token probabilities per position, weights per block)."""
    X = [add(model["token_embedding"][token], model["position_embedding"][i])
         for i, token in enumerate(tokens)]

    weights_per_block = []
    for block in model["blocks"]:
        normed = [rms_norm(x, block["attention_gamma"]) for x in X]
        outputs, weights = attention(normed, block)
        X = [add(x, out) for x, out in zip(X, outputs)]
        weights_per_block.append(weights)

        normed = [rms_norm(x, block["mlp_gamma"]) for x in X]
        X = [add(x, mlp(n, block)) for x, n in zip(X, normed)]

    probabilities = []
    for x in X:
        normed = rms_norm(x, model["final_gamma"])
        logits = [dot(normed, model["unembedding"][word]) for word in VOCAB]
        probabilities.append(softmax(logits))
    return probabilities, weights_per_block

def average_loss(model):
    """Average of -ln(probability of the correct next token)."""
    losses = []
    for sentence in SENTENCES:
        inputs, targets = sentence[:-1], sentence[1:]
        probabilities, _ = forward(model, inputs)
        for probs, target in zip(probabilities, targets):
            losses.append(-probs[VOCAB.index(target)].log())
    return sum(losses) / len(losses)

# ----------------------------------------------------------------------------
# Optimizers: turn gradients into parameter updates
# ----------------------------------------------------------------------------

class SGD:
    """Plain gradient descent."""

    def __init__(self, parameters, learning_rate):
        self.parameters = parameters
        self.learning_rate = learning_rate

    def step(self):
        for p in self.parameters:
            p.data -= self.learning_rate * p.grad

class Adam:
    """Gradient descent with a smoothed direction and a per-parameter step size."""

    BETA1 = 0.9     # how much of the old average gradient to keep
    BETA2 = 0.999   # how much of the old average squared gradient to keep
    EPSILON = 1e-8  # avoids division by zero

    def __init__(self, parameters, learning_rate):
        self.parameters = parameters
        self.learning_rate = learning_rate
        self.m = [0.0] * len(parameters)  # average gradient
        self.v = [0.0] * len(parameters)  # average squared gradient
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.parameters):
            self.m[i] = self.BETA1 * self.m[i] + (1 - self.BETA1) * p.grad
            self.v[i] = self.BETA2 * self.v[i] + (1 - self.BETA2) * p.grad ** 2

            # Both averages start at 0, so early values are too small. Fix that.
            m_hat = self.m[i] / (1 - self.BETA1 ** self.t)
            v_hat = self.v[i] / (1 - self.BETA2 ** self.t)

            p.data -= self.learning_rate * m_hat / (math.sqrt(v_hat) + self.EPSILON)

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def compute_gradients(model, parameters):
    loss = average_loss(model)
    for p in parameters:
        p.grad = 0.0  # otherwise gradients of earlier steps would add up
    loss.backward()
    return loss.data

def train(model, parameters, optimizer, steps):
    watched = model["unembedding"]["mat"][0]
    watched_steps, losses = [], []
    for step in range(steps):
        old = watched.data
        losses.append(compute_gradients(model, parameters))
        optimizer.step()
        watched_steps.append((old, watched.grad, watched.data))

    print("\nFirst steps of one parameter (W_U, word 'mat', dimension 0):")
    for old, grad, new in watched_steps[:3]:
        print(f"  value {old:7.4f}   gradient {grad:7.4f}   new value {new:7.4f}")

    print("\nLoss:")
    for step in range(0, steps, max(1, steps // 10)):
        print(f"  step {step:5}   {losses[step]:.4f}")
    print(f"  step {steps:5}   {average_loss(model).data:.4f}")

def check_gradients(model, parameters):
    """Nudges every parameter both ways and compares with backpropagation."""
    compute_gradients(model, parameters)
    nudge, worst = 1e-5, 0.0
    for p in parameters:
        original = p.data
        p.data = original + nudge
        loss_up = average_loss(model).data
        p.data = original - nudge
        loss_down = average_loss(model).data
        p.data = original
        numerical = (loss_up - loss_down) / (2 * nudge)
        worst = max(worst, abs(numerical - p.grad))
    print(f"Checked {len(parameters)} gradients, largest difference: {worst:.1e}")

# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

def show_predictions(title, model):
    print(f"\n{'=' * 64}\n{title}\n{'=' * 64}")
    print(f"{'':25}" + "".join(f"{word:>5}" for word in VOCAB))
    for sentence in SENTENCES:
        inputs = sentence[:-1]
        probabilities, _ = forward(model, inputs)
        for i, probs in enumerate(probabilities):
            text = " ".join(inputs[:i + 1])
            print(f"{text:25}" + "".join(f"{p.data:5.2f}" for p in probs)
                  + f"   correct: {sentence[i + 1]}")

    print("\nAttention weights of the last 'the':")
    for sentence in SENTENCES:
        inputs = sentence[:-1]
        _, weights_per_block = forward(model, inputs)
        for number, weights in enumerate(weights_per_block, start=1):
            row = "  ".join(f"{token} {w.data:.2f}" for token, w in zip(inputs, weights[-1]))
            print(f"  block {number}:  {row}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, help="learning rate")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--check-gradients", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    model = create_model()
    parameters = collect_parameters(model)

    if args.check_gradients:
        check_gradients(model, parameters)
        return

    print(f"{len(parameters)} parameters")
    show_predictions("BEFORE TRAINING", model)

    if args.optimizer == "adam":
        optimizer = Adam(parameters, args.lr or 0.02)
    else:
        optimizer = SGD(parameters, args.lr or 0.2)
    train(model, parameters, optimizer, args.steps)

    show_predictions("AFTER TRAINING", model)

if __name__ == "__main__":
    main()
