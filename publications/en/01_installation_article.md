<!-- Blog post — end of the Installation scenario. Drafted by the AI, published (or not) by the learner.
     Every number comes from real outputs (screenshots cited in brackets). -->

# Building an LLM from scratch, episode 0: foundations that hold

I've started a long project: build a language model from scratch with GPT-2 as the common thread,
rewrite it in Rust, then learn post-training (SFT, LoRA, DPO, GRPO). Before writing a single line of
attention, I spent a first chapter on three things: an environment that no longer moves, PyTorch
revisited through its traps, and an autograd engine rewritten by hand.

## 1. A pinned environment on a modest machine

My machine: Windows 11, a 6 GB RTX 3050 Laptop, 16 GB of RAM that is already mostly in use. Everything
is pinned: Python 3.12 and PyTorch 2.15 through `uv.lock`, Rust 1.97 through `rust-toolchain.toml`,
the UI test tools through `package-lock.json`. A `check_env.py` script reports what is missing, without
ever printing a machine name or a personal path.

The number that frames everything else: training in float32 with AdamW costs **16 bytes per
parameter** (weights, gradient, two moments), before activations. With 6 GB, you run out fast.

## 2. PyTorch, revisited through what breaks

Instead of rereading the docs, I went looking for silent errors:

- a `(3,)` prediction minus a `(3, 1)` target gives a `(3, 3)` matrix with no error: the MSE is
  **1.333 instead of 0** [CAP-I-002];
- a naive softmax on logits around 1000 returns **nan**; subtracting the max fixes it;
- without `zero_grad`, three `backward()` calls give gradients of **3, then 6, then 9**.

I also wrote the gradients of a linear layer by hand (dx = dy @ W, dW = dy.T @ x, db = dy.sum(0)) and
checked them against autograd, with a measured gap of zero. The shapes almost give you the formulas.

## 3. Rewriting autograd, small

Last module: a scalar autograd engine, based on Andrej Karpathy's micrograd idea (credit and license in
the repo, code rewritten). Each node stores its value, its gradient, its parents and its local
derivative. `backward()` sorts the graph, sets the output gradient to 1, then walks back.

What the experiments showed [CAP-I-005]:

- the computed derivative and the numerical one (central difference) differ by **1.7e-11**;
- with `=` instead of `+=` in the addition rule, `c = a + a` gives **1 instead of 2**. On `a·b + a`,
  the same bug gives the right answer: the traversal order hides it. So one test is not enough;
- my first version also accumulated gradients on intermediate nodes: two `backward()` calls gave 9
  where PyTorch gives 6. Fixed, and logged in the project's error journal;
- 40 points and 337 parameters produce **27,458 Python nodes**. That is the real lesson: one node per
  scalar does not scale, which is why GPT-2 works with tensors.

On two interleaved half-moons, the small network goes from a loss of 0.3696 to 0.0527, with 0.975
accuracy.

## 4. The method

Three rules carried me through:

1. **Tests first**, committed before the code, with the red state captured.
2. **A reference for everything**: PyTorch in float64 for autograd, golden tensors at 1e-5 for
   PyTorch, a full replay on a fresh clone at the end [CAP-TEST-INSTALL].
3. **Gates**: each module unlocks with a key earned through the previous module's exercises. It is a
   teaching lock, not security, but it forces you to do rather than read.

Next episode: BPE tokenization, written by hand.
