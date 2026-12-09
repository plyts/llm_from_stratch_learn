<!-- X thread — end of scenario S1 Foundations. Drafted by the AI, posted by the student (or not).
     Each post ≤ 280 characters (checked by scripts/check_publications.py).
     Suggested screenshots: CAP-S1-011 (attention), CAP-S1-017 (untrained GPT-2).
     Review them before posting: no key, no personal path. -->

1/8
Step two of my LLM from scratch: GPT-2 124M written by hand, from raw text to logits. Six modules, each tested before it was coded. It can't say anything yet, and that is measured. 🧵

2/8
Tokenization: a byte-level BPE written by hand, then GPT-2's 50,000 merges recovered from tiktoken's ranks. Same ids as tiktoken on 160,636 bytes. Trap: 'hello' and ' hello' are two different tokens.

3/8
Data: a window of L + 1 tokens gives one (x, y) pair, y shifted by one. Split train/val by sampling windows at random and 100% of validation positions were already seen in training. Split by position instead.

4/8
Embeddings: a lookup is one_hot @ W without the one-hot. Same result, 0.27 ms vs 336 ms. And without positions, a sentence and its reverse give the same vectors, just in another order.

5/8
Attention: dividing scores by sqrt(hd) is not decoration. With hd = 256 and no scaling, the mean max weight reaches 0.921: the softmax saturates. With scaling, 0.246. My hand-written attention matches PyTorch to 6e-07.

6/8
Block: LayerNorm, GELU and residuals by hand. Without residuals, the gradient at the input is 17 to 41 times smaller right at initialization. The MLP holds two thirds of a block's parameters.

7/8
Full GPT-2: 124,439,808 parameters, counted on the module. Untrained, its loss is 10.93 vs ln(50,257) = 10.82, and after "Hello, I am" it repeats the same token ten times. Expected: it has learned nothing.

8/8
Everything is replayed on a fresh clone and each module unlocks with the previous one's key. Next: training it. Loss, perplexity, then OpenAI's released weights.
