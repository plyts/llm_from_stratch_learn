<!-- X thread — end of scenario S4 Rust. Prepared by the AI, published by the student (or not).
     Each post ≤ 280 characters (checked by scripts/check_publications.py).
     Suggested captures: CAP-S4A-018 (GPT-2 in Rust vs PyTorch), CAP-S4B-011 (S4a-4 vs candle).
     Re-read them before publishing: no key, no personal path. -->

1/8
Step five of my LLM from scratch: rewrite everything in Rust. First by hand, with no dependency at all: a tensor, an autograd, a GPT-2. Then with candle: GPT-2, Llama 3, Qwen3 and a MoE. Same tests every time. 🧵

2/8
First compiler refusal: passing a Vec to a function moves it, and reading it afterwards is E0382. In f32, a naive softmax of [1000, 1001, 1002] returns [NaN, NaN, NaN]; subtracting the max first gives the right values.

3/8
A tensor is storage, a shape, strides and an offset. Transposing a 1024 × 1024 matrix: 0.0001 ms, nothing is copied. Making it contiguous: 5.1 ms.

4/8
My hand-written autograd in f32 against PyTorch in float64: max relative gap of 1.19e-7 on the golden gradients. The sneakiest bug: = instead of += when a node is used twice.

5/8
My GPT-2 124M in Rust reads the safetensors file with no library. Logits within 2.5e-6 relative of the PyTorch model, same tokens on three prompts. With a KV cache: 8.8 tokens/s on a shared CPU.

6/8
Then candle. A 1024 × 1024 f32 matmul: 6.5 ms, against 201 ms for my best loop and 9,905 ms for my hand-made tensor. Bit-for-bit the same result as my loop.

7/8
GPT-2 124M, SmolLM2-135M and Qwen3-0.6B in candle: the same 12 tokens as PyTorch and transformers. A 32-token prompt on GPT-2: 1,966 ms with my hand-written code, 161 ms with candle.

8/8
283 deliberate bugs written across the six modules, all caught by the tests. Everything ran on CPU: the GPU tests are still to do on my RTX 3050. Next step: post-training (SFT, LoRA, DPO, GRPO).
