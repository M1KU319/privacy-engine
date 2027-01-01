"""字符级 BiLSTM + Linear + CRF。一个原文码点对应一个标签。"""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from crf import CRF

TYPES = ("PER", "LOC", "EMAIL", "PHONE")
ADDED_TYPES = ("ID_CARD", "PASSPORT", "CREDIT_CARD")
SEVEN_TYPES = TYPES + ADDED_TYPES
PAD, UNK = 0, 1


def bio_labels(types):
    return ["O"] + [f"{prefix}-{kind}" for kind in types for prefix in ("B", "I")]


LABELS = bio_labels(TYPES)
SEVEN_LABELS = bio_labels(SEVEN_TYPES)


def make_vocab(texts):
    return {c: i for i, c in enumerate(sorted(set("".join(texts))), start=2)}


def encode_spans(text, spans, labels=LABELS):
    tags = [0] * len(text)
    last = 0
    for start, end, kind in spans:
        if not last <= start < end <= len(text):
            raise ValueError("Spans must be sorted, disjoint, nonempty and inside the text")
        begin = labels.index("B-" + kind)
        tags[start:end] = [begin] + [begin + 1] * (end - start - 1)
        last = end
    return tags


def decode_spans(tags, labels=LABELS):
    spans = []
    for pos, tag in enumerate(tags):
        if tag == 0:
            continue
        prefix, kind = labels[tag].split("-", 1)
        if prefix == "B":
            spans.append((pos, pos + 1, kind))
        else:
            start, _, _ = spans[-1]  # CRF 只返回合法的 BIO 路径
            spans[-1] = (start, pos + 1, kind)
    return spans


def batch_inputs(texts, vocab):
    ids = [torch.tensor([vocab.get(c, UNK) for c in text], dtype=torch.long) for text in texts]
    lengths = torch.tensor([len(seq) for seq in ids])
    return pad_sequence(ids, batch_first=True, padding_value=PAD), lengths


class Tagger(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=PAD)
        self.encoder = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.1)
        self.linear = nn.Linear(128, len(LABELS))
        self.crf = CRF(LABELS)

    def forward(self, ids: Tensor, lengths: Tensor) -> Tensor:
        chars = self.embedding(ids)
        # 反向 LSTM 也只能读到原文，不能从批内补齐位置起步。
        packed = pack_padded_sequence(chars, lengths, batch_first=True, enforce_sorted=False)
        output, _ = self.encoder(packed)
        states, _ = pad_packed_sequence(output, batch_first=True, total_length=ids.size(1))
        return self.linear(self.dropout(states))

    @torch.inference_mode()
    def predict(self, texts, vocab):
        result = [[] for _ in texts]
        nonempty = [i for i, text in enumerate(texts) if text]
        if nonempty:
            ids, lengths = batch_inputs([texts[i] for i in nonempty], vocab)
            paths = self.crf.decode(self(ids, lengths), lengths)
            for i, tags in zip(nonempty, paths, strict=True):
                result[i] = decode_spans(tags)
        return result
