<!-- X thread — end of scenario S2 (building). Prepared by the AI, published by the student (or not).
     Each post ≤ 280 characters (checked by scripts/check_publications.py).
     Suggested captures: CAP-S2-010 (published weights), CAP-S2-028 (bit-for-bit resume).
     Review them before posting: no key, no personal path. -->

1/8
Third step of my LLM from scratch: my hand-written GPT-2 learns, talks, then works. Pretraining, decoding, OpenAI's weights, two fine-tunings, and a training run that survives interruptions. 🧵

2/8
The loss: written naively in float32, cross-entropy returns nan from exp(89) on. Subtract the max before the exponential. On 72,096 tokens and a CPU: train 10.595 -> 2.360, val 10.532 -> 3.732.

3/8
Decoding: greedy repeats 46.4% of its 4-grams and gives a single sequence for 5 seeds. With top-p = 0.9: 3.7%. Top-p looks at the cumulative mass BEFORE each token, so the most likely one is always kept.

4/8
OpenAI's weights: transposed Conv1D, masks stored as parameters, tied head. My logits match transformers to 3.8e-7. Forgetting to transpose c_proj doesn't crash (square matrix): the loss just goes from 4.834 to 8.586.

5/8
Classifying text messages: F1 0.9407 on 1,035 test messages. But reading the last position of the batch instead of the last real token drops F1 to 0.4425. Right padding is unforgiving.

6/8
Following an instruction: prompt masked with -100. Correct answers: 0 out of 160 for base GPT-2, 68 out of 160 after fine-tuning. On an instruction never seen: 0. The model answers what it learned, not what you ask.

7/8
Training without losing anything: interruption at step 28, resume at step 20, bit-for-bit identical trajectory. Without the random generators' state, it diverges from step 21. The GPU reproduction is ready, not run yet.

8/8
Everything is replayed on a fresh clone and each module unlocks with the previous key. Next step: from GPT-2 to Llama 3, Qwen3 and mixtures of experts.
