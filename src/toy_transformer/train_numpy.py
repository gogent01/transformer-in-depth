"""
NumPy version of train_scalar.py: the same model, computed with whole arrays.

With the same settings and seed, it starts from the same weights and picks the
same batches as train_scalar.py, so the two scripts can be compared directly.

Usage (needs NumPy):
  python -m toy_transformer.train_numpy                      train on the built-in text
  python -m toy_transformer.train_numpy --text FILE          train on your own text
  python -m toy_transformer.train_numpy --optimizer sgd      plain gradient descent, not Adam
  python -m toy_transformer.train_numpy --check-gradients    compare backprop with nudging
  Other options: --steps N  --lr X  --seed N
                 --prompt "the cat"  --length N  --temperature X
                 --end-markers   learn to stop at the end of a sentence
                 --top-k N       sample only from the N likeliest tokens
                 --top-p X       sample only from the likeliest tokens that
                                 together reach probability X
                 --logprobs N    show token logprobs and the top N alternatives

Saving a trained model and using it later:
  python -m toy_transformer.train_numpy --save model.npz
  python -m toy_transformer.train_numpy --load model.npz                     asks for prompts
  python -m toy_transformer.train_numpy --load model.npz --prompt "the cat"  a single prompt

Shapes in comments: B = batch (windows), T = tokens, D = D_MODEL, K = D_K,
N = neurons, VOCAB = vocabulary size.
"""

import argparse
import json
import math
import os
import random
import re
import time

import numpy as np

DEFAULT_TEXT = """
The old lighthouse stood on a cliff above the sea. Every evening the keeper
climbed the long stairs and lit the lamp. Ships far from the shore saw the
light and turned away from the rocks. One night a storm broke the glass, and
the wind put out the flame. The keeper carried a small lantern to the top and
held it in the window until morning. When the sun rose, three ships were safe
in the harbor, and the sailors came up the hill to thank the keeper.
"""

D_MODEL = 24       # embedding size
D_K = 24           # size of the Q and K vectors
N_BLOCKS = 4
N_NEURONS = 16     # MLP neurons per block
N_POSITIONS = 32    # context length: how many tokens the model can see
BATCH_SIZE = 4     # text windows per training step

VOCAB = []         # filled in from the text by main()

END = "<end>"      # special token: generation stops when the model chooses it
SENTENCE_ENDINGS = {".", "!"}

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

def to_ids(tokens):
    """Words -> row numbers in the embedding matrix."""
    return np.array([VOCAB.index(token) for token in tokens])

def to_words(ids):
    return [VOCAB[i] for i in ids]

def make_windows(ids):
    """Every run of N_POSITIONS + 1 tokens, one per row: (windows, N_POSITIONS + 1)"""
    size = N_POSITIONS + 1
    return np.array([ids[i:i + size] for i in range(len(ids) - size + 1)])

# ----------------------------------------------------------------------------
# Autograd: arrays that remember how they were computed
# ----------------------------------------------------------------------------

class Tensor:
    """An array, plus d(loss)/d(each element) once loss.backward() has run."""

    created = 0  # counter: a result is always created after its inputs

    def __init__(self, data, inputs=(), send_back=None):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.inputs = inputs        # Tensors this one was computed from
        self.send_back = send_back  # given this tensor's grad, adds to the inputs' grads
        Tensor.created += 1
        self.order = Tensor.created

    # Each operation records the result and how gradients flow to its inputs.
    def __add__(self, other):
        other = as_tensor(other)
        def send_back(grad):
            self.grad += undo_broadcast(grad, self.data.shape)
            other.grad += undo_broadcast(grad, other.data.shape)
        return Tensor(self.data + other.data, (self, other), send_back)

    def __mul__(self, other):  # element by element
        other = as_tensor(other)
        def send_back(grad):
            self.grad += undo_broadcast(grad * other.data, self.data.shape)
            other.grad += undo_broadcast(grad * self.data, other.data.shape)
        return Tensor(self.data * other.data, (self, other), send_back)

    def __matmul__(self, other):  # matrix product
        def send_back(grad):
            self.grad += undo_broadcast(grad @ flip(other.data), self.data.shape)
            other.grad += undo_broadcast(flip(self.data) @ grad, other.data.shape)
        return Tensor(self.data @ other.data, (self, other), send_back)

    def __pow__(self, n):  # n is a plain number
        def send_back(grad):
            self.grad += grad * n * self.data ** (n - 1)
        return Tensor(self.data ** n, (self,), send_back)

    def exp(self):
        result = np.exp(self.data)
        def send_back(grad):
            self.grad += grad * result
        return Tensor(result, (self,), send_back)

    def log(self):
        def send_back(grad):
            self.grad += grad / self.data
        return Tensor(np.log(self.data), (self,), send_back)

    def relu(self):
        def send_back(grad):
            self.grad += grad * (self.data > 0)
        return Tensor(np.maximum(0, self.data), (self,), send_back)

    def transpose(self):  # swaps the last two dimensions
        def send_back(grad):
            self.grad += flip(grad)
        return Tensor(flip(self.data), (self,), send_back)

    def sum_last(self):  # sums over the last dimension, keeping it with size 1
        def send_back(grad):
            self.grad += grad  # each summand gets the sum's gradient
        return Tensor(self.data.sum(axis=-1, keepdims=True), (self,), send_back)

    def mean(self):  # of all elements
        def send_back(grad):
            self.grad += grad / self.data.size
        return Tensor(self.data.mean(), (self,), send_back)

    def rows(self, ids):  # table lookup: one row per id
        def send_back(grad):
            np.add.at(self.grad, ids, grad)  # an id used twice gets both gradients
        return Tensor(self.data[ids], (self,), send_back)

    def pick(self, ids):  # one element from each last-dimension vector
        index = ids[..., None]
        def send_back(grad):
            full = np.zeros_like(self.data)
            np.put_along_axis(full, index, grad[..., None], axis=-1)
            self.grad += full
        picked = np.take_along_axis(self.data, index, axis=-1)[..., 0]
        return Tensor(picked, (self,), send_back)

    # Everything else is built from the operations above.
    def __neg__(self):             return self * -1
    def __sub__(self, other):      return self + (-as_tensor(other))
    def __truediv__(self, other):  return self * as_tensor(other) ** -1

    def backward(self):
        """Chain rule, from this tensor (the loss) back to every input."""
        # Find everything the loss depends on.
        seen, to_visit = {self}, [self]
        while to_visit:
            for t in to_visit.pop().inputs:
                if t not in seen:
                    seen.add(t)
                    to_visit.append(t)

        # Newest first, so a tensor's gradient is complete before it is used.
        self.grad = np.ones_like(self.data)
        for t in sorted(seen, key=lambda t: t.order, reverse=True):
            if t.send_back:
                t.send_back(t.grad)

def as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)

def flip(array):
    return np.swapaxes(array, -1, -2)

def undo_broadcast(grad, shape):
    """
    NumPy stretches small arrays to fit big ones: a (D,) gamma is reused for
    every token. Each reuse contributes to the gradient, so add them up.
    """
    while grad.ndim > len(shape):              # dimensions added in front
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):        # dimensions stretched from 1
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad

# ----------------------------------------------------------------------------
# Math helpers
# ----------------------------------------------------------------------------

def softmax(scores):
    """Over the last dimension."""
    # Subtracting the largest score changes nothing but avoids overflow.
    largest = scores.data.max(axis=-1, keepdims=True)
    exps = (scores - largest).exp()
    return exps / exps.sum_last()

def rms_norm(X, gamma):
    """Over the last dimension, so each token is normalized on its own."""
    mean_square = (X * X).sum_last() / X.data.shape[-1]      # (B, T, 1)
    rms = (mean_square + 1e-8) ** 0.5                        # (B, T, 1)
    return X / rms * gamma                                   # (B, T, D)

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------

def random_vector(size):
    # Dot products grow with vector size, so larger models start smaller.
    spread = 0.5 * math.sqrt(3 / D_MODEL)
    return [random.gauss(0, spread) for _ in range(size)]

def random_matrix(rows, columns):
    return Tensor([random_vector(columns) for _ in range(rows)])

def ones(size):
    return Tensor(np.ones(size))

def create_neurons():
    """Row n of looks_for, bias and writes is neuron n."""
    # One neuron at a time, to draw random numbers in train_scalar.py's order.
    neurons = [(random_vector(D_MODEL), random_vector(1), random_vector(D_MODEL))
               for _ in range(N_NEURONS)]
    looks_for, bias, writes = zip(*neurons)
    return {
        "looks_for": Tensor(looks_for),                      # (N, D)
        "bias": Tensor([b[0] for b in bias]),                # (N,)
        "writes": Tensor(writes),                            # (N, D)
    }

def create_model():
    return {
        "token_embedding": random_matrix(len(VOCAB), D_MODEL),
        "position_embedding": random_matrix(N_POSITIONS, D_MODEL),
        "blocks": [
            {
                "W_Q": random_matrix(D_MODEL, D_K),
                "W_K": random_matrix(D_MODEL, D_K),
                "W_V": random_matrix(D_MODEL, D_MODEL),
                "neurons": create_neurons(),
                "attention_gamma": ones(D_MODEL),
                "mlp_gamma": ones(D_MODEL),
            }
            for _ in range(N_BLOCKS)
        ],
        "final_gamma": ones(D_MODEL),
        "unembedding": random_matrix(len(VOCAB), D_MODEL),   # one row per word
    }

def collect_parameters(part):
    """All trainable Tensors inside nested dicts and lists."""
    if isinstance(part, Tensor):
        return [part]
    children = part.values() if isinstance(part, dict) else part
    return [p for child in children for p in collect_parameters(child)]

# ----------------------------------------------------------------------------
# The transformer (forward pass)
# ----------------------------------------------------------------------------

def causal_mask(size):
    """0 where token i (row) may see token j (column), -1e9 where it may not."""
    return np.triu(np.full((size, size), -1e9), k=1)         # above the diagonal

def attention(X, block):
    """Returns (one output vector per token, attention weights)."""
    Q = X @ block["W_Q"]                                     # (B, T, K)
    K = X @ block["W_K"]                                     # (B, T, K)
    V = X @ block["W_V"]                                     # (B, T, D)

    # scores[i, j] = Q[i] . K[j] / sqrt(D_K), for all pairs of tokens at once
    scores = (Q @ K.transpose()) / math.sqrt(D_K)            # (B, T, T)
    tokens = X.data.shape[1]
    weights = softmax(scores + causal_mask(tokens))          # (B, T, T), rows sum to 1

    # outputs[i] = weights[i, 0] * V[0] + weights[i, 1] * V[1] + ...
    outputs = weights @ V                                    # (B, T, D)
    return outputs, weights

def mlp(X, block):
    """Processes each token on its own."""
    neurons = block["neurons"]
    matches = X @ neurons["looks_for"].transpose()           # (B, T, N)
    activations = (matches + neurons["bias"]).relu()         # (B, T, N)
    return activations @ neurons["writes"]                   # (B, T, D)

def forward(model, ids):
    """Returns (next-token probabilities per position, weights per block)."""
    tokens = ids.shape[1]                                    # ids: (B, T)
    X = (model["token_embedding"].rows(ids)
         + model["position_embedding"].rows(np.arange(tokens)))   # (B, T, D)

    weights_per_block = []
    for block in model["blocks"]:
        outputs, weights = attention(rms_norm(X, block["attention_gamma"]), block)
        X = X + outputs                                      # (B, T, D)
        X = X + mlp(rms_norm(X, block["mlp_gamma"]), block)  # (B, T, D)
        weights_per_block.append(weights)

    normed = rms_norm(X, model["final_gamma"])               # (B, T, D)
    logits = normed @ model["unembedding"].transpose()       # (B, T, VOCAB)
    return softmax(logits), weights_per_block

def average_loss(model, windows):
    """Average of -ln(probability of the correct next token)."""
    inputs, targets = windows[:, :-1], windows[:, 1:]        # (B, T) each
    probabilities, _ = forward(model, inputs)                # (B, T, VOCAB)
    correct = probabilities.pick(targets)                    # (B, T)
    return -correct.log().mean()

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
        # One number per parameter element, as before, but stored in arrays.
        self.m = [np.zeros_like(p.data) for p in parameters]  # average gradient
        self.v = [np.zeros_like(p.data) for p in parameters]  # average squared gradient
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.parameters):
            self.m[i] = self.BETA1 * self.m[i] + (1 - self.BETA1) * p.grad
            self.v[i] = self.BETA2 * self.v[i] + (1 - self.BETA2) * p.grad ** 2

            # Both averages start at 0, so early values are too small. Fix that.
            m_hat = self.m[i] / (1 - self.BETA1 ** self.t)
            v_hat = self.v[i] / (1 - self.BETA2 ** self.t)

            p.data -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.EPSILON)

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def compute_gradients(model, parameters, batch):
    loss = average_loss(model, batch)
    for p in parameters:
        p.grad = np.zeros_like(p.data)  # otherwise gradients of earlier steps add up
    loss.backward()
    return float(loss.data)

def random_batch(windows):
    chosen = random.sample(range(len(windows)), min(BATCH_SIZE, len(windows)))
    return windows[chosen]                                   # (B, N_POSITIONS + 1)

def train(model, parameters, optimizer, windows, steps):
    print("\nLoss (average over the steps since the previous line):")
    report_every = max(1, steps // 20)
    recent, start = [], time.time()
    for step in range(1, steps + 1):
        recent.append(compute_gradients(model, parameters, random_batch(windows)))
        optimizer.step()

        if step == 1 or step % report_every == 0 or step == steps:
            average = sum(recent) / len(recent)
            print(f"  step {step:5}   {average:.4f}   ({time.time() - start:.1f}s)", flush=True)
            recent = []

def count_numbers(parameters):
    return sum(p.data.size for p in parameters)

def check_gradients(model, parameters, windows):
    """Nudges random parameters both ways and compares with backpropagation."""
    batch = random_batch(windows)
    compute_gradients(model, parameters, batch)
    places = [(p, index) for p in parameters for index in np.ndindex(p.data.shape)]
    checked = random.sample(places, min(200, len(places)))
    nudge, worst = 1e-5, 0.0
    for p, index in checked:
        original = p.data[index]
        p.data[index] = original + nudge
        loss_up = average_loss(model, batch).data
        p.data[index] = original - nudge
        loss_down = average_loss(model, batch).data
        p.data[index] = original
        numerical = (loss_up - loss_down) / (2 * nudge)
        worst = max(worst, abs(numerical - p.grad[index]))
    print(f"Checked {len(checked)} of {len(places)} gradients, "
          f"largest difference: {worst:.1e}")

# ----------------------------------------------------------------------------
# Saving and loading
# ----------------------------------------------------------------------------

# Needed to rebuild the arrays in the right shapes.
SETTINGS = ["D_MODEL", "D_K", "N_BLOCKS", "N_NEURONS", "N_POSITIONS"]

def save_model(path, model):
    settings = {name: globals()[name] for name in SETTINGS}
    arrays = {f"parameter_{i}": p.data
              for i, p in enumerate(collect_parameters(model))}
    with open(path, "wb") as file:
        np.savez(file, settings=json.dumps(settings), vocab=np.array(VOCAB), **arrays)

def load_model(path):
    """Also replaces the settings and VOCAB with the saved ones."""
    with np.load(path) as saved:
        globals().update(json.loads(str(saved["settings"])))
        VOCAB[:] = saved["vocab"].tolist()

        model = create_model()                    # right shapes, random values
        parameters = collect_parameters(model)    # always in the same order
        n_saved = sum(name.startswith("parameter_") for name in saved.files)
        if n_saved != len(parameters):
            raise ValueError(f"{path} has {n_saved} arrays, this model has {len(parameters)}")
        for i, p in enumerate(parameters):
            array = saved[f"parameter_{i}"]
            if array.shape != p.data.shape:
                raise ValueError(f"array {i} in {path} has shape {array.shape}, "
                                 f"this model needs {p.data.shape}")
            p.data = array                        # replaced by learned values
    return model

# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------

def allowed_tokens(probs, top_k, top_p):
    """
    True for each token that may be sampled: (VOCAB,)
    Uses the model's own probabilities, before temperature.
    """
    order = np.argsort(-probs)                  # ids, likeliest first
    if top_k:
        order = order[:top_k]
    # A token stays if the likelier ones have not reached top_p yet. This always
    # keeps the likeliest token, and the one that crosses the limit.
    likelier_total = np.cumsum(probs[order]) - probs[order]
    if top_p < 1:
        order = order[likelier_total < top_p]

    allowed = np.zeros(len(probs), dtype=bool)
    allowed[order] = True
    return allowed

def choose_token(probs, temperature, top_k, top_p):
    """Temperature 0 takes the likeliest token, otherwise draws at random."""
    if temperature == 0:
        return VOCAB[probs.argmax()]
    # Same as dividing the logits by the temperature before softmax.
    # Scaled by the largest probability so that small powers do not underflow.
    weights = (probs / probs.max()) ** (1 / temperature)
    weights[~allowed_tokens(probs, top_k, top_p)] = 0
    return random.choices(VOCAB, weights.tolist())[0]

def next_probabilities(model, tokens):
    """The model's probability for every word to come next: (VOCAB,)"""
    context = tokens[-N_POSITIONS:]             # the model sees only these
    ids = to_ids(context)[None, :]              # (1, T): a batch of one
    probabilities, _ = forward(model, ids)      # (1, T, VOCAB)
    return probabilities.data[0, -1]

def generate(model, prompt_tokens, length, temperature, top_k, top_p):
    """
    Returns all tokens, and (token, probabilities it was chosen from) for each
    generated one. The second list includes END, the first does not.
    """
    tokens, steps = list(prompt_tokens), []
    for _ in range(length):
        probs = next_probabilities(model, tokens)
        token = choose_token(probs, temperature, top_k, top_p)
        steps.append((token, probs))
        if token == END:                        # never chosen without --end-markers
            break
        tokens.append(token)
    return tokens, steps

def score_prompt(model, prompt_tokens):
    """(token, probabilities given the tokens before it), except for the first."""
    return [(prompt_tokens[i], next_probabilities(model, prompt_tokens[:i]))
            for i in range(1, len(prompt_tokens))]

# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------

def show_predictions(title, model, windows):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    examples = [windows[0], windows[len(windows) // 2], windows[-1]]
    for window in examples:
        ids = window[None, :-1]                 # (1, T): a batch of one
        inputs, correct = to_words(window[:-1]), VOCAB[window[-1]]
        probabilities, weights_per_block = forward(model, ids)

        ranked = sorted(zip(VOCAB, probabilities.data[0, -1]), key=lambda pair: -pair[1])
        top = "  ".join(f"{word} {p:.2f}" for word, p in ranked[:3])
        print(f"\n{detokenize(inputs)} ...   correct: {correct}")
        print(f"  top 3:     {top}")
        for number, weights in enumerate(weights_per_block, start=1):
            row = "  ".join(f"{token} {w:.2f}" for token, w in zip(inputs, weights.data[0, -1]))
            print(f"  attention {number}: {row}")

def show_generated(model, prompt_tokens, args, n_top):
    tokens, steps = generate(model, prompt_tokens, args.length, args.temperature,
                             args.top_k, args.top_p)
    settings = f"temperature {args.temperature}"
    if args.top_k:
        settings += f", top-k {args.top_k}"
    if args.top_p < 1:
        settings += f", top-p {args.top_p}"
    print(f"\nGenerated ({settings}):\n  {detokenize(tokens)}")
    if n_top:
        show_logprobs("Prompt", score_prompt(model, prompt_tokens), n_top)
        show_logprobs("Generated", steps, n_top)

def show_logprobs(title, steps, n_top):
    """The model's own logprobs, before temperature is applied."""
    if not steps:
        return  # a one-word prompt: there is nothing before it to predict it from
    print(f"\n  {title:16} {'prob':>6} {'logprob':>8}   top {n_top}")
    total = 0.0
    for token, probs in steps:
        with np.errstate(divide="ignore"):      # ln(0) = -inf, without a warning
            logprobs = np.log(probs)            # (VOCAB,)
        chosen = VOCAB.index(token)
        total += logprobs[chosen]

        best = np.argsort(-probs)[:n_top]       # ids, likeliest first
        top = "  ".join(f"{VOCAB[i]} {logprobs[i]:.2f}" for i in best)
        print(f"  {token:16} {probs[chosen]:6.3f} {logprobs[chosen]:8.3f}   {top}")
    print(f"  sum {total:.3f}, average {total / len(steps):.3f}, "
          f"probability of the whole sequence {math.exp(total):.2g}")

def unknown_words(tokens):
    return [token for token in tokens if token not in VOCAB]

def ask_for_prompts(model, args):
    print("\nType the start of a text. An empty line quits.")
    while True:
        try:
            prompt = input("\nprompt> ").strip()
        except (EOFError, KeyboardInterrupt):     # Ctrl-D, Ctrl-C
            break
        if not prompt:
            break
        tokens = tokenize(prompt)
        if unknown := unknown_words(tokens):
            print(f"not in the vocabulary: {', '.join(unknown)}")
        else:
            show_generated(model, tokens, args, args.logprobs)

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
    parser.add_argument("--top-k", metavar="N", type=int, default=0,
                        help="sample only from the N likeliest tokens (0: no limit)")
    parser.add_argument("--top-p", metavar="X", type=float, default=1.0,
                        help="sample only from the likeliest tokens that together "
                             "reach probability X (1: no limit)")
    parser.add_argument("--end-markers", action="store_true",
                        help="add an end token after each sentence and stop at it")
    parser.add_argument("--logprobs", metavar="N", type=int, default=0,
                        help="show token logprobs and the top N alternatives")
    parser.add_argument("--save", metavar="FILE", help="save the trained model")
    parser.add_argument("--load", metavar="FILE",
                        help="use a saved model instead of training")
    parser.add_argument("--check-gradients", action="store_true")
    args = parser.parse_args()
    if args.temperature < 0:
        parser.error("--temperature must be 0 or more")
    if args.top_k < 0:
        parser.error("--top-k must be 0 or more")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be above 0 and at most 1")
    if args.logprobs < 0:
        parser.error("--logprobs must be 0 or more")
    if args.load and (args.save or args.text or args.check_gradients):
        parser.error("--load cannot be combined with --save, --text or --check-gradients")
    if args.save and not os.path.isdir(os.path.dirname(args.save) or "."):
        parser.error(f"no such folder: {os.path.dirname(args.save)}")  # before training
    return parser, args

def use_saved_model(parser, args):
    try:
        model = load_model(args.load)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"cannot load {args.load}: {error}")
    parameters = collect_parameters(model)
    print(f"Loaded {args.load}: vocabulary of {len(VOCAB)}, "
          f"{count_numbers(parameters)} parameters")
    random.seed(args.seed)

    if args.prompt:
        tokens = tokenize(args.prompt)
        if unknown := unknown_words(tokens):
            parser.error(f"not in the vocabulary: {', '.join(unknown)}")
        show_generated(model, tokens, args, args.logprobs)
    else:
        ask_for_prompts(model, args)

def main():
    parser, args = parse_arguments()
    if args.load:
        use_saved_model(parser, args)
        return

    if args.text:
        with open(args.text, encoding="utf-8") as file:
            text = file.read()
    else:
        text = DEFAULT_TEXT

    tokens = tokenize(text)
    if args.end_markers:
        tokens = add_end_markers(tokens)  # after tokenize, which would split "<end>"
    if len(tokens) < N_POSITIONS + 1:
        parser.error(f"the text needs at least {N_POSITIONS + 1} tokens, it has {len(tokens)}")
    VOCAB.extend(dict.fromkeys(tokens))  # unique tokens, in order of appearance
    windows = make_windows(to_ids(tokens))

    prompt_tokens = tokenize(args.prompt) if args.prompt else tokens[:2]
    if unknown := unknown_words(prompt_tokens):
        parser.error(f"not in the vocabulary: {', '.join(unknown)}")

    random.seed(args.seed)
    model = create_model()
    parameters = collect_parameters(model)
    print(f"{len(tokens)} tokens, vocabulary of {len(VOCAB)}, "
          f"{len(windows)} windows, {count_numbers(parameters)} parameters")

    if args.check_gradients:
        check_gradients(model, parameters, windows)
        return

    show_predictions("BEFORE TRAINING", model, windows)
    show_generated(model, prompt_tokens, args, n_top=0)

    if args.optimizer == "adam":
        optimizer = Adam(parameters, args.lr or 0.01)
    else:
        optimizer = SGD(parameters, args.lr or 0.2)
    train(model, parameters, optimizer, windows, args.steps)

    show_predictions("AFTER TRAINING", model, windows)
    show_generated(model, prompt_tokens, args, args.logprobs)

    if args.save:
        save_model(args.save, model)
        print(f"\nSaved to {args.save}")

if __name__ == "__main__":
    main()
