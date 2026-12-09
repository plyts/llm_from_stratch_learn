<!-- X thread — end of the Installation scenario. Drafted by the AI, published (or not) by the learner.
     Each post ≤ 280 characters (checked by scripts/check_publications.py).
     Suggested screenshots: CAP-I-005 (micrograd experiments), CAP-TEST-INSTALL (full replay).
     Review them before posting: no keys, no personal paths. -->

1/7
I'm building an LLM from scratch, with GPT-2 as the common thread, and I'll rewrite it in Rust later. First chapter done: setup. No Transformer yet, just foundations that hold. 🧵

2/7
Step 1: a pinned environment. Python 3.12, PyTorch 2.15, Rust 1.97, all locked (uv.lock, rust-toolchain.toml). A script checks the machine. On my 6 GB RTX 3050, training in float32 with AdamW costs 16 bytes per parameter.

3/7
Step 2: a PyTorch refresher through its traps. A (3,) prediction minus a (3, 1) target silently becomes (3, 3): the MSE is 1.33 instead of 0. A naive softmax on logits around 1000 returns nan.

4/7
Step 3: rewriting a scalar autograd engine, based on @karpathy's micrograd idea. Each node knows its parents and its local derivative; backward walks the graph in reverse. Gap with the numerical derivative: 1.7e-11.

5/7
The most instructive bug: writing = instead of += in the addition rule. For c = a + a, you get dc/da = 1 instead of 2. On a·b + a, the same bug goes unnoticed. One test is not enough.

6/7
And the limit: 40 points and 337 parameters make 27,458 Python nodes. Hence tensors: one node for a whole matrix.

7/7
Everything is tested before it is written, replayed on a fresh clone, and each module unlocks with the previous module's key. Next: BPE tokenization, by hand.
