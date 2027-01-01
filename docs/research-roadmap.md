# Research roadmap for on-device PII detection

How often can a small model find **every piece of personally identifiable
information (PII)** in a message when people switch between Chinese and
English? The first experiments cover names and nicknames, locations, email
addresses, and phone numbers in everyday conversation. V1.2 adds ID card
numbers, passport numbers, and credit card numbers. The detector returns
entity types and character offsets. Entity resolution and reversible
pseudonymization come later.

## Model experiments

| Stage | Architecture | Research question | Status |
| --- | --- | --- | --- |
| V1.0 | Character and type embeddings → BiLSTM → Linear → CRF | Can a compact model learn entity boundaries and valid label sequences from scratch? | Local baseline retained |
| V1.1 | Character and type embeddings → CNN → BiLSTM → Linear → CRF | Do local character patterns help separate phone numbers from order IDs and keep punctuation outside entities? | Local comparison complete |
| V1.2 | Character and type embeddings → residual CNN → BiLSTM → Linear → CRF | Does retaining the original embeddings improve coverage across seven entity types? | Local comparison complete |
| V1.3 | BiLSTM with attention before the tagging head | Does attention help when the words that identify a name or place occur far from it? | Candidate |
| V2 | Custom Transformer encoder with a tagging head | How does self-attention compare with recurrence at a similar parameter count and CPU latency? | Candidate |
| V3 | Pretrained encoder fine-tuning and knowledge distillation | Can a smaller student retain a teacher's performance on unseen names and mixed-language messages? | Candidate |

## V1.2 testing preview

The [evaluation guide](v1.2-testing.md) covers the released checkpoint.
It uses a residual CNN and character embeddings initialized from Chinese
BERT. It was trained on 50,000 messages drawn primarily from everyday
synthetic scenarios. This run uses seed 44 and the fourth epoch selected
on validation data. Weights and vocabulary differ from the first
seven-class experiment. Keep the three evaluations separate.

| Frozen set | Complete coverage of positives | False positives on negatives |
| --- | ---: | ---: |
| Daily situations | 3,425 / 3,500 | 107 / 1,500 |
| Individually written cases | 53 / 60 | 3 / 30 |
| Cross-source stress test | 3,193 / 4,023 | 66 / 96 |

The first set shares a generator with the training data. The stress test
includes longer messages and different labeling conventions. Neither
estimates the probability of protecting a real conversation.

## What the pilot revealed

The V1.0 pilot used 720 synthetic training messages, 96 validation messages,
and 96 test messages. Across three random seeds, the model fully covered
56–61 of 72 messages containing PII (77.8%–84.7%). Each run covered 19 of
24 mixed-language messages. Every run also flagged all 24 negative examples,
which consisted only of order IDs and literal placeholders.

The test set contained just eight template families. These results motivate
the next experiment. They cannot establish a real-world false positive rate.

## The next comparison

Start from the [BiLSTM–CRF baseline](https://arxiv.org/abs/1508.01991).
Add a one-dimensional convolution between the character embeddings and
the BiLSTM. [Ma and Hovy](https://aclanthology.org/P16-1101/) pool character
features within each word. Here the convolution will preserve sequence
length so the model can label each original character without a word segmenter.

Keep the data splits, seeds, training budget, and checkpoint selection rule
fixed. Compare errors on unseen cities, phone boundaries, and numeric
lookalikes. If the training set grows, retrain both variants on it.
Check whether any gains in coverage or exact matches hold across seeds,
and report changes in false positives and CPU latency alongside them.

For example, in the synthetic message `我在上海，call me later`, the location
is `上海` at Unicode code points `[2, 4)`. Predicting `在上海` covers the
location but removes the preposition during replacement. This passes the
coverage check and fails the exact match check.

## Evaluation

The proposed target is **at least 90% complete message coverage**. Report
Chinese, English, and mixed-language results separately, with an informal
conversation subset for each group.

| Measure | How to score it |
| --- | --- |
| Complete message coverage | Among messages containing PII, calculate the share where predictions cover every annotated character. |
| Exact entity match | Require the correct start, end, and type. Report precision, recall, and micro-F1, with misses broken down by type. |
| False positive rate | Measure the share of clean messages with any prediction. Separate ordinary conversation from confusing strings such as order IDs. |
| On-device cost | Record parameter count, peak memory, and p50 and p95 latency for single messages on the same CPU. |

Reserve fresh template families and entity values for final evaluation.
Keep paraphrases and substitutions of the same template in one split.

## Local development and cloud training

Develop and test each architecture locally in PyTorch. For larger experiments,
the plan is to run GPU training on [Hugging Face Jobs](https://huggingface.co/docs/hub/en/jobs)
using synthetic data. Keep user conversations and pseudonym mappings on the
device. Save the checkpoint, vocabulary, label definitions, data split, and
training configuration together, then reload them locally for CPU evaluation.
