<!-- Blog post — end of scenario S3 (Deep dive). Drafted by the AI, published by the student (or not).
     Every number comes from real outputs (captures cited in brackets), measured or computed on the
     AI's CPU machine; your machine was not measured and no GPU number appears here. The giant models
     were never run in full: only their parameter counts, file headers or a single block. Reread
     before publishing: no key, no path. -->

# Building an LLM from scratch, episode 3: reading recent architectures as diffs

At the end of episode 2, my GPT-2 could learn, decode and follow instructions. This scenario starts
from that GPT-2 and works up to the 2025 models: Llama 3, Qwen3, DeepSeek-V3, OLMo, Mistral, Gemma 3,
GPT-OSS, GLM-4.5, Kimi K2, Qwen3-Next. Eight modules, one rule: every model is checked against the
logits of the transformers library, with real weights when they fit in memory, and a miniature or a
single block otherwise. The order of the models follows Sebastian Raschka's LLMs-from-scratch; no
text or code is taken from it.

## 1. From GPT-2 to Llama 3: four changes

RMSNorm (no mean, no bias), RoPE (a rotation of coordinate pairs, so the score depends only on the
distance), SwiGLU (a learned gate in the MLP) and GQA (several query heads read the same key/value
head). On SmolLM2-135M, my logits equal those of transformers [CAP-S3-003]. The KV cache does the
rest: with a 200-token prefix, 26.6 tokens/s with the cache against 3.6 without, with identical
outputs. At 8,192 tokens in bfloat16 it takes 540 MiB with classic attention, 180 MiB with GQA and
60 MiB with a single key head.

## 2. Qwen3: normalise before rotating

Qwen3 normalises every head of q and k before RoPE. On the real Qwen3-0.6B weights, the largest
attention score stays between 12.36 and 46.83 depending on the block [CAP-S3-007]. A rounding lesson
along the way: dividing by sqrt(128) instead of multiplying by 128 ** -0.5 leaves a 4.91e-05 gap with
transformers. The same number, written differently, is not the same float32.

## 3. DeepSeek-V3: a 71 times smaller cache, a router that chooses without weighting

Per token and per block, MLA keeps a 512-number latent and a shared 64-number RoPE key, against 40,960
for the keys and values of every head: 71.11 times less [CAP-S3-011]. The router uses sigmoids; a bias
selects the groups and then the experts, and never weights their output. On random scores, keeping
only 4 groups out of 8 changes the choice for 85.9 % of the tokens. DeepSeek-V3 has 671,026,404,352
parameters, 5.46 % of them active per token.

## 4. OLMo, Mistral, Gemma 3: where the norm goes, and a cache that goes round in circles

OLMo 2 puts its norms at the output of the branches; on OLMo 2 1B, my logits equal those of
transformers [CAP-S3-015]. A sliding window limits each layer to the last W keys. Mistral 7B uses a
ring of W − 1 slots: read first, write next, and position p goes to slot p mod (W − 1). At 32,768
tokens the cache drops from 4.00 GiB to 0.50 GiB [CAP-S3-019]. My ring keeps a single memory address;
my S3-4 window used 71 over 600 tokens. Gemma 3 alternates 5 local layers for one global layer.

## 5. GPT-OSS: a sink so a head can look nowhere

Every head has a learned "sink": one more column in the softmax, dropped afterwards, which lets the
head attend to no token at all. gpt-oss-20b has 20,914,757,184 parameters, 20.0 % of them active; its
experts go from 35.60 GiB in bfloat16 to 9.46 GiB in MXFP4 (4.25 bits per number) [CAP-S3-023]. YaRN
multiplies cos and sin by 1.3466, so every score by 1.8133.

## 6. GLM-4.5 and Kimi K2: reading a config.json as a diff

From DeepSeek-V3 to Kimi K2, 20 keys of config.json change; from GLM-4.5-Air to GLM-4.5, 8
[CAP-S3-027]. Kimi K2 goes past a trillion parameters (1,026,408,209,408), 3.1 % of them active.
Stored in FP8 with 128 × 128 blocks, it keeps 50.1 % of the bfloat16 bytes. Its cache per token:
70,272 bytes, against 188,416 for GLM-4.5-Air with GQA.

## 7. Qwen3-Next and Qwen3.5: three cache-free blocks for one attention block

Three Gated DeltaNet blocks for one gated attention block. The delta rule: decay the memory, predict
the value from the key, write the error, read. On the real Qwen3.5-0.8B, my logits stay within
6.19e-07 (relative) of transformers and greedy generation is identical [CAP-S3-031]. At 262,144
tokens the cache takes 3,081.6 MiB, against 12,288 if every block had attention.

## What remains limited

The giants (DeepSeek-V3, Kimi K2, GLM-4.5, Qwen3-Next-80B) are checked through their parameter
counts, their file headers or a single block, never run in full. No GPU measurement. Speeds come from
a single pass on a shared CPU. Across the eight modules, 273 mutants (deliberate bugs) were written,
and the tests caught every one of them [CAP-S3-004 to CAP-S3-032].

## Next

Everything is replayed on a fresh clone, and each module opens with the key earned in the previous
one. Next episode: rewriting a small GPT-2 in Rust.
