<!-- Blog post — end of scenario S2 (building). Prepared by the AI, published by the student (or not).
     Every number comes from real outputs (captures cited in brackets), measured on the CPU of the
     AI's machine; your machine was not measured. The GPU reproduction (S2-6) has no number here:
     add yours (CAP-S2-USER-GPU) if you run it. -->

# Building an LLM from scratch, episode 2: training GPT-2, then fine-tuning it

At the end of episode 1, my GPT-2 had 124,439,808 parameters and could not say anything. This scenario
made it learn, talk, then work: a modest pretraining run, decoding, OpenAI's published weights, two
fine-tunings, and a long training run that survives interruptions. Six modules, each one started from
its tests.

## 1. The loss, and a first training run on CPU

Cross-entropy is computed with the maximum subtracted before the exponential: written naively in
float32, it returns nan from exp(89) on [CAP-S2-003]. Perplexity is exp(loss). Before any training,
the loss is 10.6683, slightly below ln(50,257) = 10.82; with an output head separate from the token
table, it goes back above it (3 seeds per setting).

My corpus is small: 72,096 tokens of text and code from the repository. A model with 11,453,760
parameters, 630 steps, 492.9 s on CPU: the training loss goes from 10.595 to 2.360, the validation loss
from 10.532 to 3.732 [CAP-S2-004]. The gap between the two widens (1.37 at the last step), while the
validation loss is still going down a little.

## 2. Decoding: what makes it talk, and what makes it repeat itself

Temperature sets the confidence: on my model, the entropy of the distribution goes from 0.012 nats at
T = 0.5 to 7.198 nats at T = 2 [CAP-S2-006]. Greedy decoding goes in circles: 46.4% of 4-grams
repeated, a single sequence for 5 seeds. With top-p = 0.9: 3.7%. Top-p keeps tokens as long as the
cumulative mass *before* them stays below p, so the most likely token is always kept.

## 3. OpenAI's weights, and a mistake that raises no exception

The published file holds 160 tensors. Three differences with my model: Conv1D layers that store their
weights transposed, attention masks stored as if they were parameters, and an output head shared with
the token table. Once converted, my logits match those of the transformers library to 3.8e-7
[CAP-S2-010].

The most instructive mistake: forgetting to transpose `c_proj`. The matrix is square, so nothing
crashes; the loss just goes from 4.834 to 8.586. Only the value gives the mistake away. Another
surprise: on my validation tokens, French text, with a 128-token context, GPT-2 does worse than my small
model trained on texts from the same repository (4.834 versus 4.596). With a 1,024-token context,
GPT-2 goes down to 3.719.

## 4. Classifying text messages: read the right token

A two-class head on top of GPT-2; only the last block, the final LayerNorm and the head are trained,
the rest is frozen. On a test set of 1,035 messages: accuracy 0.9845, F1 0.9407 for spam
[CAP-S2-015]. The baseline that always answers "not spam" already reaches 0.8734 accuracy: accuracy
alone says little here.

The trap: batches are padded on the right. Reading the last position of the tensor instead of the last
real token drops F1 to 0.4425. With causal attention, only the last real position has seen the whole
message.

## 5. Following an instruction: -100 on the prompt

"Instruction / Input / Response" format, with prompt and padding targets set to -100 so the loss
ignores them. On 160 test instructions, base GPT-2 answers correctly 0 times; fine-tuned for 3 epochs,
0.425 (68 out of 160) [CAP-S2-022]. Without masking the prompt, 0.344. With a single seed per variant,
I don't present this gap as established.

The limit is clear: on an instruction never seen in training ("give the first word"), 0 correct
answers. The model answers with the last word, an instruction it did see in training.

## 6. Training for a long time without losing anything

A free Colab or Kaggle session can stop at any moment. A complete checkpoint stores the weights, the
AdamW state, the step and the state of the random generators, written to a temporary file then moved
into place in one go. Simulated interruption at step 28, resume from step 20: 7 steps redone, a
bit-for-bit identical trajectory [CAP-S2-028]. Without the generators' state, it diverges from step 21;
without the optimizer's state, from step 22.

I also prepared a reduced reproduction of GPT-2 124M in Karpathy's style: 131,072 tokens per step,
1,500 steps, i.e. 50.9 times fewer tokens than his recipe, on one FineWeb-Edu file. The notebook is
ready, with automatic resume. I haven't run it yet: no GPU numbers here.

## What's next

Everything is replayed on a fresh clone, and each module unlocks with the key earned in the previous
one. Next episode: from GPT-2 to recent architectures, Llama 3, Qwen3 and mixtures of experts.
