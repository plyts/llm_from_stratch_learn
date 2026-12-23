<!-- X thread — end of scenario S3 (Deep dive). Drafted by the AI, published by the student (or not).
     Every post ≤ 280 characters (checked by scripts/check_publications.py).
     Suggested captures: CAP-S3-011 (MLA and router), CAP-S3-031 (Qwen3.5 against transformers).
     Reread them before publishing: no key, no personal path. -->

1/8
Fourth step of my LLM from scratch: from GPT-2 to the 2025 models. Llama 3, Qwen3, DeepSeek-V3, OLMo, Mistral, Gemma 3, GPT-OSS, GLM-4.5, Kimi K2, Qwen3-Next. Every model checked against the logits of transformers. 🧵

2/8
From GPT-2 to Llama 3: RMSNorm, RoPE, SwiGLU, GQA. On SmolLM2-135M, max gap 0 with transformers. With a KV cache and a 200-token prefix: 26.6 tokens/s against 3.6 without, identical outputs.

3/8
DeepSeek-V3: MLA keeps 576 numbers per token and per block instead of 40,960, a 71 times smaller cache. The router's bias picks the experts but never weights their output.

4/8
Mistral 7B: a ring of 4,095 slots per layer. At 32,768 tokens the cache drops from 4.00 GiB to 0.50 GiB. Read first, write next: otherwise the current position overwrites the oldest one before it is read.

5/8
GPT-OSS: one learned "sink" per head, an extra softmax column dropped afterwards. The head can attend to no token at all. gpt-oss-20b experts: 35.60 GiB in bfloat16, 9.46 GiB in MXFP4.

6/8
Kimi K2 read as a diff of DeepSeek-V3: 20 config.json keys change. Over a trillion parameters, 3.1 % active per token. I never ran it: parameter counts and file headers only.

7/8
Qwen3-Next: 3 Gated DeltaNet blocks for 1 attention block. On the real Qwen3.5-0.8B, relative gap 6.19e-07 with transformers, identical generation. At 262,144 tokens: a 3,081.6 MiB cache instead of 12,288.

8/8
273 deliberate bugs written across the eight modules, all caught by the tests. Everything is replayed on a fresh clone. Next step: rewriting a small GPT-2 in Rust.
