"""
Trains a toy decoder-only transformer on a paragraph of text, in plain Python,
then generates text with it.

Usage:
  python -m toy_transformer.train_scalar                      train on the built-in text
  python -m toy_transformer.train_scalar --text FILE          train on your own text
  python -m toy_transformer.train_scalar --optimizer sgd      plain gradient descent, not Adam
  python -m toy_transformer.train_scalar --check-gradients    compare backprop with nudging
  Other options: --steps N  --lr X  --seed N
                 --prompt "the cat"  --length N  --temperature X
                 --end-markers   learn to stop at the end of a sentence
"""

import argparse
import math
import random
import re
import time

DEFAULT_TEXT = """
The old lighthouse stood on a cliff above the sea. Every evening the keeper
climbed the long stairs and lit the lamp. Ships far from the shore saw the
light and turned away from the rocks. One night a storm broke the glass, and
the wind put out the flame. The keeper carried a small lantern to the top and
held it in the window until morning. When the sun rose, three ships were safe
in the harbor, and the sailors came up the hill to thank the keeper.
"""

D_MODEL = 10       # embedding size
D_K = 10           # size of the Q and K vectors
N_BLOCKS = 2
N_NEURONS = 10     # MLP neurons per block
N_POSITIONS = 8    # context length: how many tokens the model can see
BATCH_SIZE = 4     # text windows per training step

VOCAB = []         # filled in from the text by main()

END = "<end>"      # special token: generation stops when the model chooses it
SENTENCE_ENDINGS = {".", "!", "?"}

# ----------------------------------------------------------------------------
# Text: from a string to training windows, and back
# ----------------------------------------------------------------------------

def tokenize(text):
    """Lowercase words (including don't) and single punctuation marks."""
    return re.findall(r"\w+(?:'\w+)*|[^\w\s]", text.lower())

def detokenize(tokens):
    """Joins tokens, without a space before common punctuation."""
    return re.sub(r" ([.,;:!?])", r"\1", " ".join(tokens))

def add_end_markers(tokens):
    """Puts END after each sentence ("..." and "?!" get only one)."""
    result = []
    for token, next_token in zip(tokens, tokens[1:] + [None]):
        result.append(token)
        if token in SENTENCE_ENDINGS and next_token not in SENTENCE_ENDINGS:
            result.append(END)
    return result

def make_windows(tokens):
    """Every run of N_POSITIONS + 1 tokens: N inputs, each with a next token."""
    size = N_POSITIONS + 1
    return [tokens[i:i + size] for i in range(len(tokens) - size + 1)]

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
    # Dot products grow with vector size, so larger models start smaller.
    spread = 0.5 * math.sqrt(3 / D_MODEL)
    return [Value(random.gauss(0, spread)) for _ in range(size)]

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

def average_loss(model, windows):
    """Average of -ln(probability of the correct next token)."""
    losses = []
    for window in windows:
        inputs, targets = window[:-1], window[1:]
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

def compute_gradients(model, parameters, batch):
    loss = average_loss(model, batch)
    for p in parameters:
        p.grad = 0.0  # otherwise gradients of earlier steps would add up
    loss.backward()
    return loss.data

def random_batch(windows):
    return random.sample(windows, min(BATCH_SIZE, len(windows)))

def train(model, parameters, optimizer, windows, steps):
    print("\nLoss (average over the steps since the previous line):")
    report_every = max(1, steps // 20)
    recent, start = [], time.time()
    for step in range(1, steps + 1):
        recent.append(compute_gradients(model, parameters, random_batch(windows)))
        optimizer.step()

        if step == 1 or step % report_every == 0 or step == steps:
            average = sum(recent) / len(recent)
            print(f"  step {step:5}   {average:.4f}   ({time.time() - start:.0f}s)", flush=True)
            recent = []

def check_gradients(model, parameters, windows):
    """Nudges random parameters both ways and compares with backpropagation."""
    batch = random_batch(windows)
    compute_gradients(model, parameters, batch)
    checked = random.sample(parameters, min(200, len(parameters)))
    nudge, worst = 1e-5, 0.0
    for p in checked:
        original = p.data
        p.data = original + nudge
        loss_up = average_loss(model, batch).data
        p.data = original - nudge
        loss_down = average_loss(model, batch).data
        p.data = original
        numerical = (loss_up - loss_down) / (2 * nudge)
        worst = max(worst, abs(numerical - p.grad))
    print(f"Checked {len(checked)} of {len(parameters)} gradients, "
          f"largest difference: {worst:.1e}")

# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------

def choose_token(probabilities, temperature):
    """Temperature 0 takes the likeliest token, otherwise draws at random."""
    probs = [p.data for p in probabilities]
    if temperature == 0:
        return VOCAB[probs.index(max(probs))]
    # Same as dividing the logits by the temperature before softmax.
    # Scaled by the largest probability so that small powers do not underflow.
    largest = max(probs)
    weights = [(p / largest) ** (1 / temperature) for p in probs]
    return random.choices(VOCAB, weights)[0]

def generate(model, prompt_tokens, length, temperature):
    tokens = list(prompt_tokens)
    for _ in range(length):
        context = tokens[-N_POSITIONS:]         # the model sees only these
        probabilities, _ = forward(model, context)
        token = choose_token(probabilities[-1], temperature)
        if token == END:                        # never chosen without --end-markers
            break
        tokens.append(token)
    return tokens

# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

def show_predictions(title, model, windows):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    examples = [windows[0], windows[len(windows) // 2], windows[-1]]
    for window in examples:
        inputs, correct = window[:-1], window[-1]
        probabilities, weights_per_block = forward(model, inputs)

        ranked = sorted(zip(VOCAB, probabilities[-1]), key=lambda pair: -pair[1].data)
        top = "  ".join(f"{word} {p.data:.2f}" for word, p in ranked[:3])
        print(f"\n{detokenize(inputs)} ...   correct: {correct}")
        print(f"  top 3:     {top}")
        for number, weights in enumerate(weights_per_block, start=1):
            row = "  ".join(f"{token} {w.data:.2f}" for token, w in zip(inputs, weights[-1]))
            print(f"  attention {number}: {row}")

def show_generated(model, prompt_tokens, length, temperature):
    tokens = generate(model, prompt_tokens, length, temperature)
    print(f"\nGenerated (temperature {temperature}):\n  {detokenize(tokens)}")

# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", help="file to train on")
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, help="learning rate")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--prompt", help="start of the generated text")
    parser.add_argument("--length", type=int, default=40, help="tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--end-markers", action="store_true",
                        help="add an end token after each sentence and stop at it")
    parser.add_argument("--check-gradients", action="store_true")
    args = parser.parse_args()
    if args.temperature < 0:
        parser.error("--temperature must be 0 or more")
    return parser, args

def main():
    parser, args = parse_arguments()

    if args.text:
        with open(args.text, encoding="utf-8") as file:
            text = file.read()
    else:
        text = DEFAULT_TEXT

    tokens = tokenize(text)
    if args.end_markers:
        tokens = add_end_markers(tokens)  # after tokenize, which would split "<end>"
    windows = make_windows(tokens)
    if not windows:
        parser.error(f"the text needs at least {N_POSITIONS + 1} tokens, it has {len(tokens)}")
    VOCAB.extend(dict.fromkeys(tokens))  # unique tokens, in order of appearance

    prompt_tokens = tokenize(args.prompt) if args.prompt else tokens[:2]
    unknown = [token for token in prompt_tokens if token not in VOCAB]
    if unknown:
        parser.error(f"not in the vocabulary: {', '.join(unknown)}")

    random.seed(args.seed)
    model = create_model()
    parameters = collect_parameters(model)
    print(f"{len(tokens)} tokens, vocabulary of {len(VOCAB)}, "
          f"{len(windows)} windows, {len(parameters)} parameters")

    if args.check_gradients:
        check_gradients(model, parameters, windows)
        return

    show_predictions("BEFORE TRAINING", model, windows)
    show_generated(model, prompt_tokens, args.length, args.temperature)

    if args.optimizer == "adam":
        optimizer = Adam(parameters, args.lr or 0.01)
    else:
        optimizer = SGD(parameters, args.lr or 0.2)
    train(model, parameters, optimizer, windows, args.steps)

    show_predictions("AFTER TRAINING", model, windows)
    show_generated(model, prompt_tokens, args.length, args.temperature)

if __name__ == "__main__":
    main()
