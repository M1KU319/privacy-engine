# V1.2 BERT preview assets

The [project license](../../../LICENSE) covers the project's own work. Third-party
materials retain their respective licenses. The [Apache License, Version 2.0](LICENSE-Apache-2.0.txt)
is included with this preview.

## Detector

`model.pt` is the original CPU checkpoint from seed 44, epoch 4, selected on
validation entity micro-F1. Its 1,006,367 trainable parameters include a
64-dimensional character embedding, an 8-dimensional character-type
embedding, a width-three residual convolution, two 300-unit peephole LSTMs,
a projection and a constrained BIO CRF. This is an inference and evaluation
package. It omits the training splits, optimizer and experiment logs.

The character initializer comes from Google's
[Chinese BERT](https://huggingface.co/google-bert/bert-base-chinese/tree/8f23c25b06e129b6c986331a13d8d025a92cf0ea)
(Apache-2.0). We selected 8,000 single-code-point input vectors, fit PCA to
the 1,282 training characters with matching vectors, reduced 768 dimensions
to 64 and rescaled each row. Training updated the resulting character
embeddings. The other 33 training characters started with random vectors.
`bert.pt` stores the transformed lookup table for optional inference on
unseen characters. The original Transformer is not required.

The 50,000 training messages comprised 49,550 project-generated examples,
300 synthetic negative examples from
[cjhwong / Seatbelt PII Tagger Data](https://huggingface.co/datasets/cjhwong/seatbelt-pii-tagger-data/tree/c4cb9c022a8d9e19bb39c53f232f4c7cce947270)
and 150 synthetic rule examples from
[CheezOne / PII Synthetic](https://huggingface.co/datasets/CheezOne/pii-synthetic-chinese-japanese-korean-english/tree/6aaac27b845637b231b5025b7869d1464aa6ea02).
Both dataset cards specify Apache-2.0.

## Evaluation

The project generated `daily.jsonl` (5,000 held-out messages) and
`pilot.jsonl` (96 earlier examples) and separately authored `notes.jsonl`
(90 diagnostic messages). They contain fictional examples. Never use their
numbers or addresses to contact anyone.

The optional [preparation script](../prepare_pressure.py) downloads four
pinned test files from the following three sources when explicitly requested.
The original files stay on the tester's machine. The repository provides
zero-based row indices. It selects a subset, maps labels to seven project
types, merges adjacent given names and surnames, and combines them with
the 96 pilot messages. See [file revisions and checksums](../sources.json).

| Source | Selected messages | Source license |
| --- | ---: | --- |
| [CheezOne / PII Synthetic](https://huggingface.co/datasets/CheezOne/pii-synthetic-chinese-japanese-korean-english) | 1,000 rule and 364 LLM | Apache-2.0 |
| [wan9yu / PII Bench ZH](https://huggingface.co/datasets/wan9yu/pii-bench-zh) | 2,496 chat | Apache-2.0 |
| [aitrainingdatabroker / PII Span Benchmark Hard](https://huggingface.co/datasets/aitrainingdatabroker/pii-span-benchmark-hard) | 163 hard cases | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The [test protocol](../../../docs/v1.2-testing.md) explains coverage, false
positives, and known limitations. The [runner](../preview.py) pins the SHA-256
digests of both model files, each evaluation split and each prediction sequence.
