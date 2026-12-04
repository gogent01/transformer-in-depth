# Answers: parameters, memory and compute

Answers to [model_sizes.md](model_sizes.md). Try the exercises first.

## Exercise 1

### 1. Parameters

Write down both sides of every matrix. The side that touches the token's vector is
`D_MODEL` (64) wide. Only Q and K are `D_K` (32) wide.

```
per block:  attention   W_Q 64·32 + W_K 64·32 + W_V 64·64      =   8,192
            MLP         looks_for 256·64 + writes 256·64 + 256 =  33,024
            norms       2 · 64                                 =     128
                                                                ────────
                                                                  41,344  · 4 blocks = 165,376

embedding        2,000 · 64 = 128,000
unembedding      2,000 · 64 = 128,000
positions          128 · 64 =   8,192
final norm                  =      64
                                                                ────────
total                                                            429,632
```

### 2. Share of embedding and unembedding

256,000 / 429,632 ≈ **60%**. With the position table and the final norm,
everything outside the blocks is 264,256, or 62%.

So most of a small model's parameters are vocabulary tables, and only 38% are in
the blocks. Blocks grow with `L · D_MODEL²` and the tables with
`V · D_MODEL`, so in large models it's the other way round: in Llama 3.1 405B the
tables are about 1%.

A share of parameters is not a share of work, though. The embedding is a lookup
and costs no compute (question 5 shows the other side).

### 3. Memory

```
weights, fp32:    429,632 · 4  = 1,718,528 bytes ≈ 1.7 MB
training state:   429,632 · 16 = 6,874,112 bytes ≈ 6.9 MB
KV cache:         (K 32 + V 64) · 4 blocks · 4 bytes · 128 tokens = 196,608 bytes ≈ 197 KB
```

The cache stores vectors, one K and one V per token and block, so their widths
are added. Here K and V have different widths, so `2 · width` would be wrong.

### 4. Compute

Leave out the two lookups (embedding and positions):

```
parameters that compute:  429,632 − 128,000 − 8,192 = 293,440
forward:                  2 · 293,440               = 586,880 FLOPs per token
training:                 6 · 293,440 · 5,000,000   ≈ 8.8 · 10¹² FLOPs
```

That's about 9 milliseconds of a modern GPU at full speed.

### 5. Unembedding vs blocks

```
unembedding:  2 · 2,000 · 64 = 256,000 FLOPs per token
all blocks:   2 · 165,376    = 330,752
```

The unembedding is 44% of the forward pass. With a large vocabulary and a small
`D_MODEL`, scoring every vocabulary token is a big part of the cost.

### Common mistakes

- Counting `N_NEURONS / 2` rows in each MLP matrix. Every neuron has a row in
  **both** `looks_for` and `writes`.
- Using `D_K` for the MLP or the embeddings. `D_K` is only the width of Q and K.
- Counting each norm as 1 parameter. It has one scale per dimension.
- Forgetting the position table and the final norm.

## Exercise 1b

### 1. Parameters

```
per block:  attention   W_Q 96·48 + W_K 96·48 + W_V 96·96      =  18,432
            MLP         looks_for 384·96 + writes 384·96 + 384 =  74,112
            norms       2 · 96                                 =     192
                                                                ────────
                                                                  92,736  · 6 blocks = 556,416

embedding        5,000 · 96 = 480,000
unembedding      5,000 · 96 = 480,000
positions          256 · 96 =  24,576
final norm                  =      96
                                                                ──────────
total                                                            1,541,088
```

### 2. Share outside the blocks

984,672 / 1,541,088 ≈ **64%**. Embedding and unembedding alone are 62%.

### 3. Memory

```
weights, fp32:    1,541,088 · 4  =  6,164,352 bytes ≈ 6.2 MB
training state:  1,541,088 · 16 = 24,657,408 bytes ≈ 24.7 MB
KV cache:         (K 48 + V 96) · 6 blocks · 4 bytes · 256 tokens = 884,736 bytes ≈ 885 KB
```

### 4. Compute

```
parameters that compute:  1,541,088 − 480,000 − 24,576 = 1,036,512
forward:                  2 · 1,036,512                = 2,073,024 FLOPs per token
training:                 6 · 1,036,512 · 20,000,000   ≈ 1.24 · 10¹⁴ FLOPs
```

### 5. Unembedding vs blocks

```
unembedding:  2 · 5,000 · 96 =   960,000 FLOPs per token
all blocks:   2 · 556,416    = 1,112,832
```

The unembedding is 46% of the forward pass. Its share of the parameters is only
31%, and the embedding has a share of parameters but costs nothing. Shares of
parameters and of compute can differ a lot.

## Exercise 2

### 1. Parameters

40 query heads × 128 = 5,120 wide. 8 K/V heads × 128 = 1,024 wide.

```
W_Q   5,120 · 5,120 = 26,214,400
W_K   5,120 · 1,024 =  5,242,880
W_V   5,120 · 1,024 =  5,242,880
W_O   5,120 · 5,120 = 26,214,400      the 40 joined head outputs → D_MODEL
                      ──────────
attention             62,914,560
MLP   3 · 5,120 · 13,824 = 212,336,640   gate, up and down
norms 2 · 5,120          =      10,240
                      ──────────
per block            275,261,440  · 40 = 11,010,457,600

embedding     150,000 · 5,120 = 768,000,000
unembedding   150,000 · 5,120 = 768,000,000
final norm                    =       5,120
                                ──────────────
total                           12,546,462,720  ≈ 12.5B
```

### 2. Weights

12,546,462,720 · 2 bytes ≈ **25.1 GB**.

### 3. KV cache

Only the 8 K/V heads are cached, not the 40 query heads:

```
per token:          (K 1,024 + V 1,024) · 40 blocks · 2 bytes = 163,840 bytes ≈ 164 KB
per conversation:   163,840 · 32,768                          ≈ 5.4 GB
```

With 40 K/V heads, the cache would be 5 times larger. Saving this memory is why
query heads share K/V heads.

### 4. Tokens that fit on an 80 GB GPU

```
(80 − 25.1) GB / 163,840 bytes ≈ 335,000 tokens
```

That's about ten full 32k-token conversations at once.

### 5. Compute and Chinchilla

```
parameters that compute:  12,546,462,720 − 768,000,000  = 11,778,462,720
forward:                  2 · 11,778,462,720            ≈ 23.6 · 10⁹ FLOPs per token
training:                 6 · 11,778,462,720 · 10¹³     ≈ 7.1 · 10²³ FLOPs
Chinchilla-optimal:       20 · 12.55 · 10⁹              ≈ 251 · 10⁹ tokens
10 trillion is            10¹³ / 251 · 10⁹              ≈ 40 times more
```

Chinchilla counts all parameters, including embeddings. Counting only the
parameters that compute gives 236 billion tokens and 42 times, which is close
enough.

## Exercise 3

### 1. Parameters of the parts

32 query heads × 128 = 4,096 wide. 4 K/V heads × 128 = 512 wide.

```
attention       W_Q 4,096·4,096 + W_K 4,096·512 + W_V 4,096·512 + W_O 4,096·4,096
                = 16,777,216 + 2,097,152 + 2,097,152 + 16,777,216   =    37,748,736
one expert      3 · 4,096 · 1,536                                   =    18,874,368
router          4,096 · 128                                         =       524,288
MoE layer       (128 routed + 1 shared) · 18,874,368 + router       = 2,435,317,760   total
                (8 chosen + 1 shared)   · 18,874,368 + router       =   170,393,600   active
ordinary MLP    3 · 4,096 · 12,288                                  =   150,994,944
```

Norms are 2 · 4,096 = 8,192 per block.

### 2. Total and active parameters

```
ordinary block           37,748,736 +   150,994,944 + 8,192 =   188,751,872   all active
MoE block, total         37,748,736 + 2,435,317,760 + 8,192 = 2,473,074,688
MoE block, active        37,748,736 +   170,393,600 + 8,192 =   208,150,528

                                   total     active per token
2 ordinary blocks            377,503,744          377,503,744
46 MoE blocks            113,761,435,648        9,574,924,288
embedding + unembedding    1,310,720,000        1,310,720,000
final norm                         4,096                4,096
                         ───────────────      ───────────────
                         115,449,663,488       11,263,152,128
                                  ≈ 115B              ≈ 11.3B
```

About 10% of the parameters are used for each token.

### 3. Memory

Memory follows the **total**, because any token may need any expert.

```
bf16:             115,449,663,488 · 2  ≈ 230.9 GB
fp8:              115,449,663,488 · 1  ≈ 115.4 GB
training state:   115,449,663,488 · 16 ≈ 1.85 TB  →  1.85 TB / 80 GB = 23.1  →  24 GPUs
```

### 4. Training FLOPs

Compute follows the **active** parameters, without the embedding lookup:

```
parameters that compute:  11,263,152,128 − 655,360,000 = 10,607,792,128
training:                 6 · 10,607,792,128 · 2 · 10¹³ ≈ 1.27 · 10²⁴ FLOPs
```

### 5. Training time

```
1.27 · 10²⁴ / (4,096 · 10¹⁵ · 0.4) ≈ 777,000 s ≈ 9 days
```

### 6. Compared with a dense model of 11.3B parameters

| | This MoE model | Dense, 11.3B |
|---|---|---|
| FLOPs per token, training time | about the same | about the same |
| KV cache | the same (same attention) | the same |
| Weights in memory | 231 GB | 23 GB |
| Parameters, so room for knowledge | 115B | 11B |
| Quality | usually clearly better | worse |
| Extra work | routing, balancing the experts' load, spreading experts over GPUs | none |

That's the appeal of mixture of experts: about ten times the parameters for the
same compute. The price is memory and engineering.
