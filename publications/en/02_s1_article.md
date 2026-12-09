<!-- Blog post — end of scenario S1 Foundations. Drafted by the AI, posted by the student (or not).
     Every number comes from real outputs (screenshots cited in brackets), measured on the AI's
     machine CPU; the student's machine was not measured. -->

# Building an LLM from scratch, episode 1: GPT-2 by hand

After a first scenario on foundations, I moved to the core: rewriting GPT-2 124M piece by piece, from
raw text to logits. Six modules, each started with its tests. At the end, the model exists, it has
the right number of parameters, and it cannot say anything. That is the expected result.

## 1. Tokenization: recovering GPT-2 from scratch

A byte-level BPE starts from 256 ids: no word is ever unknown. On "aaabdaaabac", three merges take
11 bytes down to 5 tokens [CAP-S1-002]. I then recovered GPT-2's 50,000 merges from the ranks shipped
in tiktoken. My encoder produces the same ids as tiktoken on 160,636 bytes of text, but it is about
70 times slower: 33,720 tokens/s in pure Python versus 2,395,626 for tiktoken, written in Rust.

The traps are worth it: "hello" and "hello" with a leading space are two different tokens;
"12345678" becomes "123", "45", "678"; the same article costs 1,411 tokens in French and 984 in
English.

## 2. Data: the sliding window, and an easy leak

L + 1 tokens make one pair: x is the first L, y the last L. The stride sets the size of an epoch: on
94,629 tokens with L = 256, a stride of 1 shows each token about 255 times, a stride of 256 once
[CAP-S1-005].

The mistake to avoid: drawing validation windows at random among all windows. With a stride of 1,
**100%** of validation positions were also seen in training. Splitting the token sequence by position,
before building windows, brings that to 0.

## 3. Embeddings: a table row

An embedding is a one-hot vector times a matrix. Reading the row directly is better: same result,
**0.27 ms versus 336 ms**, and 196 MiB of one-hot avoided [CAP-S1-008]. GPT-2's embeddings (tokens and
positions) hold 39,383,808 parameters, 31.6% of the model. Without position embeddings, a sentence and
its reverse give the same vectors up to order: word order disappears.

## 4. Attention: the formula, and why each piece

softmax(q·kᵀ / √hd + mask)·v. The causal mask stops a token from reading the future: changing the end
of a sentence changes nothing at its start (measured difference: 0). Dividing by √hd is not
decoration: without it, for hd = 256, the mean max softmax weight reaches 0.921; with it, 0.246
[CAP-S1-011]. My hand-written attention matches PyTorch's to 6e-07, but it is 6 times slower.

## 5. The block: communicate, then compute

x = x + attn(ln_1(x)), then x = x + mlp(ln_2(x)). LayerNorm and GELU written by hand, an MLP from C to
4C and back, 12C² + 13C parameters per block, 66.6% of them in the MLP [CAP-S1-014]. The experiment
that taught me the most: without residual connections, the gradient at the input is 17 to 41 times
smaller right at initialization. It has limits too: at initialization, normalizing before or after
each sublayer gives the same gradient, so it says nothing about that difference.

## 6. Full GPT-2, untrained

Embeddings, 12 blocks, a final LayerNorm, an output head sharing its weights with the token table:
**124,439,808 parameters**, counted on the real module (163,037,184 without the sharing), 474.7 MiB in
float32 [CAP-S1-017]. The projections writing into the residual stream start smaller, as in the GPT-2
paper: after 12 blocks the stream has a standard deviation of 0.294 instead of 1.576.

And the model knows nothing. Its loss on real text is 10.93, against ln(50,257) = 10.82: the loss of a
model spreading its bets almost at random. After "Hello, I am", greedy generation repeats the same
token ten times. On CPU, without a cache, generating one token after 1,000 tokens of context takes
1.3 s.

## Next

Everything is replayed on a fresh clone, and each module unlocks with the key earned in the previous
one. Next episode: training it. Loss, perplexity, then OpenAI's released weights.
