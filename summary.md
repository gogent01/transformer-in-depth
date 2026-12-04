# How transformers work: summary

Learnings from a transfomer architecture study session based on Chip Huyen's 
"AI Engineering" book, internet sources, questions-and-answers with Claude
and coding exploration. It covers **decoder-only** models (GPT-style) unless stated 
otherwise.

Statements marked **[measured]** come from running these scripts. Their settings
are given, as the constants in the files may have changed since. The rest is
general knowledge, simplified in places.

## Contents

1. [The whole picture](#1-the-whole-picture)
2. [Tokens, embeddings and position](#2-tokens-embeddings-and-position)
3. [Attention](#3-attention)
4. [MLP](#4-mlp)
5. [Residual connections and normalization](#5-residual-connections-and-normalization)
6. [Worked example](#6-worked-example-the-cat-sat)
7. [From vectors to text](#7-from-vectors-to-text)
8. [Training](#8-training)
9. [Experiments and findings](#9-experiments-and-findings)
10. [Real models](#10-real-models)
11. [Misconceptions cleared up](#11-misconceptions-cleared-up)

## Notation

Each symbol is also explained where it first appears. Sizes are for one block
and one attention head, as in our scripts.

| Symbol | Meaning | Size |
|---|---|---|
| `D_MODEL` | size of each token's vector (embedding size) | |
| `D_K` | size of K/V matrix hidden dimension (it can be smaller or larger than that of `D_MODEL`) | |
| `N_NEURONS` | MLP neurons per block | |
| `x` | one token's vector | `D_MODEL` |
| `X` | all token vectors, one row per token | tokens × `D_MODEL` |
| `W_Q`, `W_K` | learned query and key matrices | `D_MODEL × D_K` |
| `W_V` | learned value matrix | `D_MODEL × D_MODEL` |
| Q, K, V | queries, keys and values: `X` times the matrices above | tokens × `D_K` for Q and K, tokens × `D_MODEL` for V |
| `x_i`, `q_i`, `k_j` | row *i* or *j*: one token's vector, query or key | |
| `W_O` | learned matrix that mixes the outputs of several heads | `D_MODEL × D_MODEL` |
| `looks_for`, `writes` | learned MLP matrices, one row per neuron | `N_NEURONS × D_MODEL` |
| `bias` | learned MLP thresholds, one per neuron | `N_NEURONS` |
| `γ` (`gamma`) | learned scales in normalization, one per dimension | `D_MODEL` |
| `W_U` | unembedding matrix: one learned vector per vocabulary token | `D_MODEL` × vocabulary |
| logits | scores from `W_U`, one per vocabulary token, before softmax | vocabulary |
| `·` | multiplication. For matrices, the matrix product | |
| `ᵀ` | transpose: rows become columns | |

---

## 1. The whole picture

1. The input is split into **tokens**.
2. Each token gets its **embedding** vector, plus **position** information.
3. In each block:
   - **Attention:** each token compares its query (Q) with the keys (K) of itself
     and all earlier tokens. The scores become weights, and the weighted sum of
     the values (V) is *added* to the token's vector.
   - **MLP:** each token is processed on its own. Neurons look for patterns, and
     the vectors written by matching neurons are *added* to the token's vector.
4. After the last block, the vector is normalized and compared with every
   vocabulary token by the **unembedding** matrix `W_U`, which holds one learned
   vector per token. This gives one score per token, called a **logit**. Softmax
   turns the logits into probabilities.
5. To generate, take the last token's probabilities, choose a token, append
   it, and repeat.

```
token ids
   │  embedding + position
   ▼
   x ─────────────────────────(+)────────────────────(+)────► next block
   │                           ▲    │                  ▲
   └─ normalize ─ attention ───┘    └─ normalize ─ MLP ┘

after the last block:  normalize ─ · W_U ─ softmax ─► probabilities
```

In the diagram, `x` is one token's vector. The code (`train_numpy.py`) works on
`X`, which holds all of them, one row per token. `rms_norm` is the normalization
from section 5, and the `gamma` weights are its learned scales:

```python
outputs, weights = attention(rms_norm(X, block["attention_gamma"]), block)
X = X + outputs
X = X + mlp(rms_norm(X, block["mlp_gamma"]), block)
```

**Attention moves information between tokens. The MLP processes what each token
has gathered**, and adds knowledge that isn't in the text. The split isn't strict.

## 2. Tokens, embeddings and position

**Tokens.** LLM tokenizers split text into pieces and keep endings, capitals,
spaces and punctuation. Nothing is stemmed or lemmatized, so nothing has to be
reversed on output: token ids map back to text. Subword tokenizers such as
byte-pair encoding build rare words and typos from smaller pieces, down to single
bytes in byte-level versions. Our scripts use a simple word tokenizer, so words
not in the training text can't be used.

**Embedding.** A lookup table with one vector per vocabulary token. Each vector
has size `D_MODEL`, and it stays the same through all blocks. The table
is part of the model, starts random, and is trained together with everything
else. A word starts with the same vector wherever it appears. Context is added by
the blocks.

**What the numbers mean.** Every token's vector is read by the same matrices, so
a property must mean the same for all tokens. But it is usually a *direction*
(a mix of many coordinates), not a single coordinate. The toy `forward.py` aligns
properties with coordinates (`[noun, verb, function word]`) for readability.

**Position.** The original transformer and our scripts add a position vector to
the embedding. Many modern models instead rotate Q and K inside attention (RoPE).

## 3. Attention

```
Q = X · W_Q      what each token looks for
K = X · W_K      what each token offers to be found by
V = X · W_V      what each token hands over if attended to

scores  = Q · Kᵀ / √D_K
weights = softmax(scores)       meaning each row sums to 1
output  = weights · V
```

`X` holds the normalized token vectors, one row per token. `W_Q`, `W_K` and `W_V`
are learned matrices, the same for every token. Q and K have `D_K` columns: the
size of the space where they are compared. Dividing by `√D_K` keeps the scores at
a similar scale whatever that size is.

Multiplying by `W_Q`, `W_K` and `W_V` happens within one token. Tokens meet in
exactly two places: the dot product `q_i · k_j` (row *i* of Q, the query of token
*i*, with row *j* of K), and the weighted sum of V's.

**Causal mask.** Token *i* sees itself and earlier tokens only. The scalar scripts
use `range(i + 1)`. The NumPy version adds -1e9 to the scores above the diagonal,
so softmax gives them zero weight.

**All properties against all.** Writing out the dot product, with `x_i` as row *i*
of `X`, gives

```
q_i · k_j = x_i · (W_Q · W_Kᵀ) · x_jᵀ
```

The matrix in the middle is a `D_MODEL × D_MODEL` table: if the reader has
property A and the other token has property B, how much does the score change?

**`D_K` is a free choice.** It need not equal `D_MODEL`. Each dimension is one
matching "question". The table's rank is at most `D_K`, so going above `D_MODEL`
adds no expressive power.

**Multiple heads.** Several attention operations run side by side, each with
smaller Q, K and V. The total number of parameters is about the same. What differs
is the number of softmaxes. Split the dimensions of Q and K into two groups, and
let `s₁` and `s₂` be the parts of the scores that each group adds up:

```
one head:   softmax(s₁ + s₂)               one set of weights for everything
two heads:  softmax(s₁) and softmax(s₂)    two independent sets
```

So one token can take its subject from "cat" and its place from "mat" at the same
time. A single head would have to blend both with the same weights.

**`W_O`** is a learned matrix that mixes the joined head outputs, so that each
head can write in any direction. With a single head whose V is `D_MODEL` wide,
`W_V` can absorb it, so our scripts omit it.

## 4. MLP

Three operations per token, on its normalized vector `x`. `looks_for` and
`writes` are learned `N_NEURONS × D_MODEL` matrices, and `bias` holds one learned
number per neuron:

```
1. matches     = x · looks_forᵀ + bias      D_MODEL numbers → N_NEURONS numbers
2. activations = relu(matches)              negative numbers become 0
3. output      = activations · writes       N_NEURONS numbers → D_MODEL numbers
```

- Row *n* of `looks_for` and `writes` is neuron *n*. A neuron is a soft rule: *if
  the vector matches this pattern, add that vector, in proportion to the match*.
- The bias sets the threshold.
- Parameters: `2·N_NEURONS·D_MODEL + N_NEURONS`. Multiplications per token:
  `2·N_NEURONS·D_MODEL`.
- Step 2 is the only nonlinear one. Without it, steps 1 and 3 would collapse into
  a single linear step.

**The parallel with attention:** both end in a weighted sum that is added to the
vector. In attention, weights come from matching other tokens, and what is added
is their V's. In the MLP, weights come from matching learned patterns, and what
is added is learned and fixed.

**Knowledge** is stored in these weights because it reduces prediction error in
training. A fact is usually spread over many neurons, and one neuron often takes
part in many unrelated facts. How exactly it works is an open research question.

Modern models often use gated MLPs such as SwiGLU (two `looks_for` matrices whose
results are multiplied), and mixture of experts (many MLPs, a few used per token).

## 5. Residual connections and normalization

**Residual connections** (`X + ...`) make each layer add a change instead of
replacing the vector. A token's final vector is a running sum:

```
x_final = embedding + attn₁ + mlp₁ + attn₂ + mlp₂ + ...
```

Information survives, and so do gradients: the derivative of `x + F(x)` is
`1 + F'(x)`, so the 1 gives the error signal a direct path back.

**Normalization** keeps the numbers entering each layer at a similar scale. It is
applied to each token on its own:

```
RMSNorm(x) = γ * x / sqrt(mean(x²))        γ is learned, one number per dimension
```

`rms_norm(X)` returns a new array. The layer reads the normalized copy, and its
result is added to the **unnormalized** vector (*pre-norm*). Since the stream is
never normalized along the way, one last normalization comes before `W_U`.

## 6. Example: "the cat sat"

From `forward.py`, with hand-picked weights and dimensions `[noun, verb, function
word]`. This is the path of "sat" **[measured]**:

| Step | Vector | Meaning|
|---|---|---|
| embedding + position | [0.00, 2.00, 0.20] | just "sat" |
| + attention 1 | [1.62, 2.05, 0.35] | reads mostly "cat" (weight 0.93) |
| + MLP 1 | [1.91, 2.17, 1.76] | "noun and verb seen" → function word expected |
| + attention 2 | [3.09, 2.45, 2.77] | reads the processed "the" and "cat" |
| + MLP 2 | [3.32, 3.32, 4.40] | |
| normalize, `W_U`, softmax | | **"on"** with 62% probability|

The score of "sat" for "cat" in block 1:

```
q_sat = [3.45, 0.00, 0.17]     k_cat = [1.73, 0.00, 0.09]
score = (3.45·1.73 + 0.17·0.09) / √3 ≈ 3.45     → weight 0.93 after softmax
```

MLP 1 for "sat": activations `[0.29, 1.41, 0.12, 0]`. Scaling and adding the
neurons' `writes` vectors gives `[0.29, 0.12, 1.41]`.

## 7. From vectors to text

**The output vectors are never combined.** Each position is turned into
probabilities on its own, predicting the token that *follows* it. The combining
has already happened inside attention.

- **Generation** uses only the last position. Earlier tokens still go through the
  blocks, because the last token reads their K and V in every block. Their logits,
  and their Q and output in the final block, aren't needed.
- **Training** uses every position, as each has a known next token.

**KV cache.** Thanks to the causal mask, a new token can't change earlier ones.
Real systems process the prompt once (*prefill*), keep all K and V, and then
process only the newest token at each step (*decode*). Q isn't cached, because it
only builds its own token's output. Our scripts recompute everything.

**Choosing a token**

| Method | What it does |
|---|---|
| Temperature 0 (greedy) | takes the likeliest token. Can loop and can miss a better sequence |
| Temperature *T* | draws with weights `p^(1/T)`, where `p` is each token's probability. Below 1 sharpens, above 1 evens out |
| Top-k | draws only from the *k* likeliest tokens |
| Top-p | draws from the likeliest tokens until they reach probability *p*. Adapts to how sure the model is |

In `train_numpy.py`, top-k and top-p use the probabilities before temperature.
Some other tools apply temperature first. The default seed is fixed (1), so
repeated runs give the same output.

**Logprobs.** The natural logarithm of a probability. Closer to 0 is more likely.
A sequence's logprob is the sum over its tokens, and the training loss is the
average of `-logprob` of the correct tokens.

**Stopping.** Either a rule in the loop (stop at a full stop), or a special token
such as `<end>` added to the training text, which the model learns to predict.

## 8. Training

All parameters change together:

1. **Forward pass** on a batch of text windows.
2. **Loss:** average of `-ln(probability of the correct next token)`. A model that
   guesses uniformly has a loss of `ln(vocabulary size)`.
3. **Backward pass:** the chain rule from the loss back to every parameter gives
   its gradient. `Value` (one number) and `Tensor` (one array) implement this.
4. **Update:** move each parameter a little against its gradient.

For softmax with this loss, the gradient of each logit is `probability - target`.
For matrices `C = A · B`: `A.grad += C.grad · Bᵀ` and `B.grad += Aᵀ · C.grad`. When
NumPy stretches a small array, its gradient is summed over all its uses
(`undo_broadcast`).

**Adam** improves on plain gradient descent by keeping two averages per parameter.
For a parameter `w` with gradient `g`, and a learning rate (base step size) `lr`:

```
m = 0.9   · m + 0.1   · g        direction
v = 0.999 · v + 0.001 · g²       typical size
w = w - lr · m̂ / (√v̂ + 1e-8)     (m̂, v̂: corrected for starting at 0)
```

`m̂ / √v̂` acts like a consistency score: near ±1 for steady gradients of any size,
near 0 for ones that keep changing sign.

**What keeps good values?** Near a good value the gradient shrinks. If an update
damages something useful, the examples that rely on it push back.

**Stopping.** Large models usually train for a planned budget. Small ones often
stop when the loss on *held-out* text stops improving.

**Local minima** are less of a problem than intuition suggests. With very many
parameters, zero-gradient points are more often saddle points, there are many good
solutions, and noise from batches helps. There is no guarantee of the global best.

## 9. Experiments and findings

All **[measured]**.

**Two sentences** (`train_sentences.py` with `D_MODEL = D_K = 3`, 4 neurons, 182
parameters, 500 steps). "the cat sat on the mat" and "the dog sat on the rug".

- Loss went from 2.24 to 0.1397. The minimum is 0.1386, not 0, because the first
  "the" can be followed by "cat" or "dog". The model learned exactly 0.50 / 0.50.
- Of seeds 1-10, nine reached about 0.14 with both Adam and SGD. Seed 2 stalled at
  0.28: it couldn't tell "mat" from "rug". It was a plateau, not a trap. With 3,000
  Adam steps it reached 0.1387.

**A paragraph** (98-token lighthouse text, `D_MODEL = 10`, 20 neurons, context 8,
2,790 parameters, 600 steps). Loss 4.61 → 0.18, recited the whole text.

**Scalar vs. NumPy** (`D_MODEL = 10`, 10 neurons, context 8, batch 4).

- Same seed, same run: losses differ by at most 2.7e-15 over 60 steps.
- 272.6 ms → 0.673 ms per step, **405× faster**. A prototype with `D_MODEL = 16`
  was about 3,000× faster. One array operation costs about the same Python
  overhead however large the array is.

**`D_K`** (Agile Principles text, `D_MODEL = 10`, 10 neurons, context 12, 1,500 steps,
5 seeds). Mean loss 0.157-0.173, with overlapping ranges. Memorizing a short text
doesn't need elaborate matching.

**Overfitting** (3,636-token amphibian text, first 90% for training, context 32, no
end markers, averages of 3 seeds). Loss is shown as seen / unseen text, where unseen
is the last 10%. Predicting words by overall frequency gives **6.06** on the unseen
part. Full tables: [results/amphibia.md](results/amphibia.md), reproduced with
`experiments/amphibia.py`.

| Model | Parameters | Step 100 | Step 800 | Last step |
|---|---|---|---|---|
| `D_MODEL` = 8, 2 blocks, 16 neurons | 16,168 | 5.69 / 6.35 | 3.38 / 7.91 | 1.53 / 19.34 |
| `D_MODEL` = 24, 4 blocks, 16 neurons | 55,864 | 5.03 / 6.59 | 1.25 / 11.99 | 0.26 / 19.76 |
| `D_MODEL` = 64, 4 blocks, 128 neurons | 237,376 | 4.50 / 6.57 | 0.27 / 11.09 | 0.15 / 12.94 |

(Last step: 6,000, or 3,000 for the largest. Learning rate 0.01 for `D_MODEL` = 24, else
0.003. Batch 4 for `D_MODEL` = 24, else 8.)

- No run beat simple word counting on unseen text at any step measured. The lowest
  unseen loss was 6.32. A falling training loss can look like progress when it isn't.
- The limit is **data**, not model size: 60% of the distinct words occur only once,
  29% of the words in the last 10% never appear in the first 90%, and 79% of its
  word pairs don't either. The split also puts a different section of the article
  in the unseen part, so it is a harsh test.

**Generation** (`D_MODEL` = 24 model above, trained on the whole text with end markers for
3,000 steps, 3 training seeds, 8 prompts). *Copied* is the share of four-word
sequences ending in a generated word that appear in the text, a rough measure.

| | Outputs | Stopped by itself | Copied |
|---|---|---|---|
| Temperature 0 | 24 | 100% | 71% |
| Temperature 0.8 | 72 | 97% | 58% |

- The model learned to use the end marker, but mostly stitches copied pieces
  together: "salamanders have a license to catch bullfrogs for food."
- Copied pieces can form a false statement. "Frogs do not have" gives "frogs do not
  have lungs." (temperature 0, training seed 1). The generated part is 100% copied,
  from "some species of *salamanders* do not have lungs." But the text also says
  that adult amphibians have lungs.

## 10. Real models

**Types**

| Type | Examples | Typical use |
|---|---|---|
| Decoder-only | GPT, Llama | chat, code, text generation |
| Encoder-only | BERT, many embedding models | classification, search |
| Encoder-decoder | original transformer, T5, Whisper | translation, speech to text |

An encoder has no causal mask, because it doesn't predict anything. In an
encoder-decoder, *cross-attention* takes Q from the target and K and V from the
encoder's output. A decoder-only model puts prompt and output in one sequence.

**Sizes** (1 December 2026)

| | Llama 3.1 405B | DeepSeek-V3 | DeepSeek-V4-Pro | Kimi K3 |
|---|---|---|---|---|
| `D_MODEL` | 16,384 | 7,168 | 7,168 | 7,168 |
| Blocks | 126 | 61 | 61 | 93 |
| Attention heads | 128 | 128 | 128 | 96 |
| MLP neurons per block | 53,248 | 526,336 (18,432 used) | 1,182,720 (21,504 used) | 2,758,656 (55,296 used) |
| Neurons per expert | – | 2,048 | 3,072 | 3,072 |
| Experts used / total | – | 8 / 256 + 1 shared | 6 / 384 + 1 shared | 16 / 896 + 2 shared |
| Vocabulary | 128,256 | 129,280 | 129,280 | 163,840 |
| Embedding table (vocabulary × `D_MODEL`) | ~2.1 billion | ~0.93 billion | ~0.93 billion | ~1.2 billion |
| Context (max tokens) | ~128,000 | 163,840 | 1,048,576 | 1,048,576 |
| Total parameters | 405 billion | 671 billion | ~1.6 trillion | ~2.8 trillion |

Shared experts run for every token. The first 3 blocks of DeepSeek-V3 and the
first block of Kimi K3 have an ordinary MLP instead of experts (18,432 and
33,792 neurons). All four models also have an output matrix the same size as the
embedding table.

Sources: [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783), and the
configuration files of
[DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json),
[DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/raw/main/config.json) and
[Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json).

**Exercises.** [Calculating parameters, memory and compute](exercises/model_sizes.md)
from a model's settings: two small models, a mid-size dense model and a
mixture-of-experts model, with [answers](exercises/model_sizes_answers.md).

**From base model to assistant**

| Stage | Data | Result |
|---|---|---|
| Pretraining (self-supervised) | trillions of tokens | continues text |
| Supervised fine-tuning | example conversations, loss on the replies only | answers in a chat format |
| Preference training | pairs of replies, one marked better | preferred style and behavior |
| Reinforcement learning | tasks with checkable results | better reasoning and tool use |

The same weights are updated further, and the architecture stays the same.
Knowledge and language come mostly from pretraining.

## 11. Misconceptions cleared up

| It may seem that | Actually |
|---|---|
| The output vectors are combined for the output layer | Each position is projected on its own, and only the last is used to generate |
| Computing the earlier positions is wasted | The last token reads their K and V in every block |
| Attention output is the block's output | It is added to the input, and the MLP follows |
| Each token attends only to earlier tokens | It also attends to itself |
| Q/K/V multiplication mixes tokens | It works within one token. The dot product and the weighted sum mix them |
| Normalization changes the vector that moves on | Layers read a normalized copy. The result is added to the unnormalized vector |
| Embedding and unembedding are separate models | They are matrices, trained together with the rest |
| One embedding coordinate is one property | Usually a direction across many coordinates |
| `D_K` must equal `D_MODEL` | It is a free choice |
| Many small heads equal one large head | They have separate softmaxes, so separate choices of tokens |
| Text is stemmed before the model sees it | Tokenizers keep word forms, so nothing has to be undone |
| A bigger model fixes messy output | With too little text it only memorizes faster |
