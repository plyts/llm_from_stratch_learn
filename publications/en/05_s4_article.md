<!-- Blog post — end of scenario S4 Rust. Prepared by the AI, published by the student (or not).
     Every figure comes from real outputs (captures cited in brackets), measured on the AI's shared
     CPU (4 vCPU); your machine was not measured, and no GPU figure appears here: the CUDA steps are
     still to run on your RTX 3050. Re-read before publishing: no key, no path. -->

# Building an LLM from scratch, episode 4: rewriting everything in Rust

The first three episodes were in Python, with PyTorch doing the heavy lifting. This scenario walks
the same road in Rust, in two stages. First by hand, with no dependency at all: a tensor, an
autograd, then a GPT-2 that reads its own weight file. Then with candle, Hugging Face's tensor
library: GPT-2, Llama 3, Qwen3 and a DeepSeek-V3-style mixture of experts. One rule never changes:
each module passes the same equivalence tests as its Python version, against golden values computed
in float64.

## 1. The compiler as first reviewer

Passing a `Vec<f32>` to a function moves it: reading it afterwards is refused (error E0382,
"borrow of moved value") [CAP-S4A-002]. You quickly learn to borrow (`&[f32]`) rather than copy:
summing 4 million f32 takes 3.0 ms through a borrow, 5.7 ms with a copy [CAP-S4A-005]. f32 has its
own traps: exp(89) overflows, so a naive softmax of [1000, 1001, 1002] returns [NaN, NaN, NaN];
subtracting the maximum first gives [0.090, 0.245, 0.665].

## 2. A hand-made tensor

A tensor is flat storage, a shape, strides and an offset. Transposing, slicing or permuting only
touches the last three: transposing a 1024 × 1024 matrix takes 0.0001 ms and shares the storage, its
contiguous copy 5.1 ms [CAP-S4A-009]. Loop order matters as much as the code: for a 512 × 512
product, i-j-k takes 99.6 ms and i-k-j 12.7 ms, for the same result.

## 3. A hand-made autograd

A computation graph, a reverse topological order, and gradients that accumulate. Against PyTorch in
float64, my f32 autograd stays within 1.19e-7 relative on the golden gradients [CAP-S4A-013]. The bug
that taught me the most: writing `=` instead of `+=` in a single place. It only shows when the node
already received a gradient, that is when it is used twice; the tests had to be drawn on purpose to
catch it.

## 4. A GPT-2 in Rust, with no library

The safetensors header is enough to know everything: 160 tensors, 124,439,808 parameters
[CAP-S4A-017]. Then the forward pass, then the KV cache: for 12 tokens after a 5-token prompt, it
computes 16 positions instead of 126, which gives 8.8 tokens/s. Against the PyTorch GPT-2 of
episode 2, the logits stay within 2.54e-6 relative at most, and the chosen tokens are the same on
three prompts [CAP-S4A-018].

## 5. candle: the same tensor model, much faster

candle keeps exactly the same model (storage, shape, strides, offset), but almost every operation
returns a `Result`, and broadcasting is explicit. On a 1024 × 1024 f32 matmul, candle takes 6.5 ms,
my best loop 201 ms and my hand-made tensor 9,905 ms, with a result bit-for-bit identical to my loop
[CAP-S4B-004]. In bf16, the same product is 3.9e-3 relative away from the exact result, in f16
4.9e-4.

## 6. Four architectures in one codebase

GPT-2, Llama 3, Qwen3 and a DeepSeek-V3-style MoE share loading, norms, RoPE, grouped attention and
the cache. What changes fits in a few lines: Qwen3's QK-norm, Llama 3's RoPE scaling, DeepSeek-V3's
router (a bias to choose the experts, never to weight their output). On the real weights of GPT-2
124M, SmolLM2-135M and Qwen3-0.6B, candle gives the same 12 tokens as PyTorch and transformers
[CAP-S4B-010]. On a 32-token prompt, GPT-2 takes 1,965.7 ms with my hand-written code and 161.1 ms
with candle [CAP-S4B-011].

One gap resisted me: on SmolLM2, candle's logits were 4.2e-4 away from transformers', beyond my usual
tolerance. Not a bug: compared with a float64 computation, candle's float32 matmul on CPU drifts about
7 times more than PyTorch's. So the real-weight tolerance is 1e-4 of the largest logit, the golden
files stay at 1e-5, and the test also checks that the argmax does not change.

## What stays limited

Everything ran on a shared CPU, in float32, with a single run per speed measurement. No GPU
measurement: candle's CUDA tests are still to run on my RTX 3050. Across the six modules, 283 mutants
(deliberate bugs) were written, and the tests caught all of them [CAP-S4A-004 to CAP-S4B-012].

## What's next

Everything is replayed on a fresh clone, and each module opens with the key earned in the previous
one. Next episode: post-training, with SFT, LoRA, DPO and GRPO.
