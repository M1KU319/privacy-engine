"""V1 正式实验。对照 Huang 等图 2、7 和式 (5)，以原文码点为时间步。"""

from functools import lru_cache
import unicodedata

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from crf import CRF
from model import PAD, SEVEN_TYPES, TYPES, UNK, bio_labels, decode_spans


ARCH = "char-type-peephole-bilstm-crf-v1"
CNN_ARCH = "char-type-cnn-peephole-bilstm-crf-v1.1"
RESIDUAL_ARCH = "char-type-residual-cnn-peephole-bilstm-crf-v1.2"
TYPE_NAMES = ("PAD", "HAN", "UPPER", "LOWER", "LETTER", "DIGIT", "SPACE",
              "PUNCT", "SYMBOL", "OTHER")


@lru_cache(maxsize=8192)
def type_id(ch: str) -> int:
    """从原始字符分类。即使字符 ID 是 UNK，也保留其类别。"""
    if unicodedata.name(ch, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")):
        return 1
    if ch.isupper():
        return 2
    if ch.islower():
        return 3
    if ch.isalpha():
        return 4
    if ch.isdecimal():
        return 5
    if ch.isspace():
        return 6
    return {"P": 7, "S": 8}.get(unicodedata.category(ch)[0], 9)


def features(text, vocab):
    return torch.tensor([[vocab.get(c, UNK), type_id(c)] for c in text], dtype=torch.long)


class PeepholeLSTM(nn.Module):
    """一个方向。输入投影按整批计算，三个对角矩阵用向量表示。"""

    def __init__(self, input_size: int, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.x = nn.Linear(input_size, 4 * hidden)
        self.h = nn.Linear(hidden, 4 * hidden, bias=False)
        self.w_ci = nn.Parameter(torch.zeros(hidden))
        self.w_cf = nn.Parameter(torch.zeros(hidden))
        self.w_co = nn.Parameter(torch.zeros(hidden))
        nn.init.zeros_(self.x.bias)
        nn.init.ones_(self.x.bias[hidden:2 * hidden])

    def forward(self, inputs: Tensor) -> Tensor:
        # 时间在第一维。反向分支在调用前只翻转各句的有效前缀。
        h = inputs.new_zeros(inputs.size(1), self.hidden)
        c = torch.zeros_like(h)
        output = []
        for x in self.x(inputs).unbind(0):
            i, f, g, o = (x + self.h(h)).chunk(4, dim=-1)
            i = torch.sigmoid(i + self.w_ci * c)
            f = torch.sigmoid(f + self.w_cf * c)
            c = f * c + i * torch.tanh(g)
            o = torch.sigmoid(o + self.w_co * c)
            h = o * torch.tanh(c)
            output.append(h)
        return torch.stack(output)


class PaperTagger(nn.Module):
    """拼接字符与类别向量，可选等长卷积，逐位置双向编码和 CRF 解码。"""

    def __init__(self, vocab_size: int, char_dim=64, type_dim=8, hidden=300, cnn_kernel=None,
                 residual=False, entity_types=TYPES):
        super().__init__()
        self.entity_types = tuple(entity_types)
        if self.entity_types not in (TYPES, SEVEN_TYPES):
            raise ValueError("Unknown entity types or label order")
        if type(residual) is not bool or (residual and cnn_kernel is None):
            raise ValueError("A residual connection requires a CNN")
        self.residual = residual
        self.labels = bio_labels(self.entity_types)
        self.char_embedding = nn.Embedding(vocab_size, char_dim, padding_idx=PAD)
        self.type_embedding = nn.Embedding(len(TYPE_NAMES), type_dim, padding_idx=PAD)
        self.fwd = PeepholeLSTM(char_dim + type_dim, hidden)
        self.bwd = PeepholeLSTM(char_dim + type_dim, hidden)
        self.linear = nn.Linear(hidden * 2, len(self.labels))
        # 图 8 的直接特征连接在字符任务上的对应实现。只用字符类别，不引入实体词典。
        self.type_scores = nn.Linear(type_dim, len(self.labels), bias=False)
        nn.init.zeros_(self.type_scores.weight)
        self.crf = CRF(self.labels)
        # 式 (5) 最后一步停在末标签，保留初始转移，不另学句尾分数。
        self.crf.end.requires_grad_(False)
        # 卷积最后初始化，同一标签集和种子下三组的共享参数初值一致。
        self.cnn = None
        if cnn_kernel is not None:
            if type(cnn_kernel) is not int or cnn_kernel < 1 or cnn_kernel % 2 == 0:
                raise ValueError("CNN kernel width must be an odd positive integer")
            channels = char_dim + type_dim
            self.cnn = nn.Conv1d(channels, channels, cnn_kernel, padding=cnn_kernel // 2)

    @property
    def architecture(self):
        if self.residual:
            return RESIDUAL_ARCH
        return CNN_ARCH if self.cnn is not None else ARCH

    def forward(self, ids: Tensor, lengths: Tensor) -> Tensor:
        chars = self.char_embedding(ids[..., 0])
        kinds = self.type_embedding(ids[..., 1])
        x = torch.cat((chars, kinds), dim=-1)
        t = torch.arange(x.size(1), device=x.device)[:, None]
        length = lengths.to(x.device)[None, :]
        if self.cnn is not None:
            # [B,T,C] → [B,C,T] → [B,T,C]。卷积前隔离右侧补齐，卷积后清除偏置。
            pad = (t >= length).T.unsqueeze(-1)
            channels = x.masked_fill(pad, 0).transpose(1, 2)
            local = self.cnn(channels).relu().transpose(1, 2)
            # 恒等分支保留原始字符和类别嵌入，包括负值。
            x = (x + local if self.residual else local).masked_fill(pad, 0)
        x = x.transpose(0, 1).contiguous()
        rev = torch.where(t < length, length - 1 - t, t)

        def reverse_valid(seq):
            return seq.gather(0, rev[..., None].expand_as(seq))

        left = self.fwd(x)
        right = reverse_valid(self.bwd(reverse_valid(x)))
        states = torch.cat([left, right], dim=-1).transpose(0, 1)
        return self.linear(states) + self.type_scores(kinds)

    @torch.inference_mode()
    def predict(self, texts, vocab):
        result = [[] for _ in texts]
        ix = [i for i, text in enumerate(texts) if text]
        if ix:
            seqs = [features(texts[i], vocab) for i in ix]
            lengths = torch.tensor([len(s) for s in seqs])
            batch = pad_sequence(seqs, batch_first=True).to(self.linear.weight.device)
            paths = self.crf.decode(self(batch, lengths), lengths)
            for i, tags in zip(ix, paths, strict=True):
                result[i] = decode_spans(tags, self.labels)
        return result
