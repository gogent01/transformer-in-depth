# Exercises: parameters, memory and compute

Exercises on calculating a model's size and cost from its settings, from
small models like the ones in this repo up to a mixture-of-experts model.
Answers: [model_sizes_answers.md](model_sizes_answers.md).

Symbols follow the [notation in the summary](../summary.md#notation).

## How to calculate

### Parameters

Add up the matrices. `D` = `D_MODEL`, `L` = blocks, `V` = vocabulary,
`N` = `N_NEURONS`.

| Part | Parameters | Notes |
|---|---|---|
| Token embedding | `V · D` | |
| Position embedding | `context · D` | only if learned. RoPE has none |
| Attention, per block | `W_Q`, `W_K`: `D · D_K` each. `W_V`: `D · D` | one head, as in our scripts |
| | `W_Q`, `W_O`: `D · (heads · head_size)` each. `W_K`, `W_V`: `D · (kv_heads · head_size)` each | several heads, with K and V heads shared by groups of query heads |
| MLP, per block | ReLU or GELU: `2 · D · N`, plus `N` biases if any. SwiGLU: `3 · D · N` | |
| MoE, per block | experts × one expert's MLP, plus the router `D · experts` | |
| Norms | `D` each: 2 per block, plus 1 final | |
| Unembedding | `V · D` | 0 if it shares the embedding table |

Every matrix that touches the token's vector is `D_MODEL` wide on that side. The
other side is `D_K`, `heads · head_size`, `kv_heads · head_size` or `N_NEURONS`.

For mixture-of-experts models, give two numbers. **Total** parameters include
every expert and decide memory. **Active** parameters are what one token passes
through, and decide compute.

Check with Llama 3.1 405B (`D` = 16,384, 126 blocks, 128 query heads and 8 K/V
heads of size 128, SwiGLU with `N` = 53,248, `V` = 128,256):

```
attention   2 · 16,384 · 16,384 + 2 · 16,384 · 1,024   ≈   571M
MLP         3 · 16,384 · 53,248                        ≈ 2,617M
per block                                              ≈  3.19B  · 126 = 401.6B
embedding + unembedding   2 · 128,256 · 16,384         ≈   4.2B
total                                                  ≈ 405.8B
```

### Memory

- **Weights:** parameters × bytes per parameter. fp32 is 4 bytes, bf16 2, fp8 1,
  int4 0.5.
- **KV cache:** for every token, each block stores one K and one V vector:
  `(K width + V width) · blocks · bytes` per token. With several heads, each width
  is `kv_heads · head_size`.
- **Training state:** about 16 bytes per parameter with Adam: weights, gradients,
  a full-precision copy of the weights, and Adam's two averages. Activations
  saved for the backward pass come on top.

### Compute

- A matrix product `(m × k) · (k × n)` costs `2 · m · k · n` FLOPs: one multiply
  and one add per pair.
- So each parameter in a matrix costs **2 FLOPs per token** in the forward pass,
  and about **6** in training (forward plus backward).
- **Training FLOPs ≈ 6 · parameters · tokens.** Use active parameters for MoE.
- Time = FLOPs / (GPUs · peak FLOP/s per GPU · utilization). Utilization is
  typically 30-50%.
- *Chinchilla:* for a fixed compute budget, about 20 training tokens per parameter
  gives the best model. Modern models train on far more, because a smaller model
  is cheaper to run afterwards.

## Rules for all exercises

- Count weight matrices, MLP biases (only where stated) and norm scales (2 per
  block, plus 1 final).
- Embedding and unembedding are separate tables.
- In FLOPs, leave out the embedding and position lookups, which only copy rows,
  and attention's `Q · Kᵀ` and `weights · V`, which have no parameters.
- 1 KB = 10³ bytes, 1 MB = 10⁶, 1 GB = 10⁹, 1 TB = 10¹².

## Exercise 1: a small model

| Setting | Value |
|---|---|
| Vocabulary | 2,000 |
| Context | 128, **learned** position embeddings |
| `D_MODEL` | 64 |
| `D_K` | 32 |
| Blocks | 4 |
| Attention | 1 head: `W_Q`, `W_K`, `W_V` only (no `W_O`). `W_V` is `D_MODEL × D_MODEL` |
| MLP | ReLU, `N_NEURONS` = 256, **with** biases |

1. Parameters per block (attention, MLP and norms separately), and the total.
2. What share of the total is embedding plus unembedding? What does that say about
   small models?
3. Weights in fp32. Training state at 16 bytes per parameter. KV cache in fp32 for
   one sequence that fills the whole context.
4. Forward FLOPs per token, and training FLOPs for 5 million tokens.
5. Per token, compare the forward FLOPs of the unembedding with those of all
   blocks together.

## Exercise 1b: one more small model

| Setting | Value |
|---|---|
| Vocabulary | 5,000 |
| Context | 256, **learned** position embeddings |
| `D_MODEL` | 96 |
| `D_K` | 48 |
| Blocks | 6 |
| Attention | 1 head: `W_Q`, `W_K`, `W_V` only (no `W_O`). `W_V` is `D_MODEL × D_MODEL` |
| MLP | ReLU, `N_NEURONS` = 384, **with** biases |

1. Parameters per block (attention, MLP and norms separately), and the total.
2. What share of the total lies outside the blocks?
3. Weights in fp32. Training state at 16 bytes per parameter. KV cache in fp32 for
   one sequence that fills the whole context.
4. Forward FLOPs per token, and training FLOPs for 20 million tokens.
5. Per token, compare the forward FLOPs of the unembedding with those of all
   blocks together.

## Exercise 2: a mid-size dense model

| Setting | Value |
|---|---|
| Vocabulary | 150,000 |
| Position | RoPE |
| `D_MODEL` | 5,120 |
| Blocks | 40 |
| Attention | 40 query heads of size 128, **8 K/V heads** of size 128, `W_O` included |
| MLP | SwiGLU, `N_NEURONS` = 13,824, no biases |

1. Attention parameters per block (`W_Q`, `W_K`, `W_V`, `W_O` separately), MLP
   parameters per block, and the total.
2. Weights in bf16.
3. KV cache per token in bf16, and for one conversation of 32,768 tokens.
4. One 80 GB GPU holds the bf16 weights. How many tokens of KV cache fit in the
   rest of its memory? Ignore everything else.
5. Forward FLOPs per token. Training FLOPs for 10 trillion tokens. How many tokens
   would be Chinchilla-optimal, and how many times more is 10 trillion?

## Exercise 3: a mixture-of-experts model

| Setting | Value |
|---|---|
| Vocabulary | 160,000 |
| Position | RoPE |
| `D_MODEL` | 4,096 |
| Blocks | 48 |
| Attention | 32 query heads of size 128, **4 K/V heads** of size 128, `W_O` included |
| Blocks 1-2 | an ordinary SwiGLU MLP, `N_NEURONS` = 12,288 |
| Blocks 3-48 | MoE: **128 routed experts**, of which **8** are used per token, plus **1 shared expert** used for every token. Every expert is a SwiGLU MLP with 1,536 neurons. Router: `D_MODEL × 128`, no bias |

1. Parameters of: attention per block, one expert, one MoE layer (total, and
   active per token), and the ordinary MLP.
2. **Total** parameters, and **active** parameters per token, for the whole model.
3. Weights in bf16 and in fp8. The minimum number of 80 GB GPUs that can hold the
   training state at 16 bytes per parameter.
4. Training FLOPs for 20 trillion tokens.
5. Training time in days on 4,096 GPUs, each with a peak of 10¹⁵ FLOP/s, at 40%
   utilization.
6. Without calculating: compare this model with a dense model that has as many
   parameters as this one has active. What is the same, and what differs?
