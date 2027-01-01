"""批量线性链 CRF。训练和 Viterbi 解码共用 BIO 约束。"""

import torch
from torch import Tensor, nn


class CRF(nn.Module):
    def __init__(self, labels: list[str]):
        super().__init__()
        size = len(labels)
        self.start = nn.Parameter(torch.zeros(size))
        self.end = nn.Parameter(torch.zeros(size))
        self.transitions = nn.Parameter(torch.zeros(size, size))  # [前一标签, 当前标签]

        inside = torch.tensor([label.startswith("I-") for label in labels])
        blocked = torch.zeros(size, size, dtype=torch.bool)
        for j, label in enumerate(labels):
            if label.startswith("I-"):
                begin = "B-" + label[2:]
                if begin not in labels:
                    raise ValueError(f"{label} requires {begin}")
                blocked[:, j] = torch.tensor([prev not in (begin, label) for prev in labels])
        self.register_buffer("blocked_start", inside)
        self.register_buffer("blocked_transition", blocked)

    def _scores(self, emissions: Tensor, lengths: Tensor):
        width = emissions.size(1)
        if ((lengths < 1) | (lengths > width)).any():
            raise ValueError("Expected 1 <= length <= sequence width")
        mask = torch.arange(width, device=emissions.device) < lengths.to(emissions.device)[:, None]
        start = self.start.masked_fill(self.blocked_start, -torch.inf)
        steps = self.transitions.masked_fill(self.blocked_transition, -torch.inf)
        return mask, start, steps

    def forward(self, emissions: Tensor, tags: Tensor, lengths: Tensor) -> Tensor:
        """返回批内平均负对数似然。输入为 [B,T,K]、[B,T] 和 [B]，右侧补齐。"""
        mask, start, steps = self._scores(emissions, lengths)
        last = lengths.to(tags.device) - 1
        gold = start[tags[:, 0]] + self.end[tags.gather(1, last[:, None]).squeeze(1)]
        edges = steps[tags[:, :-1], tags[:, 1:]]
        gold = gold + edges.masked_fill(~mask[:, 1:], 0).sum(1)
        if gold.isneginf().any():
            raise ValueError("Invalid BIO sequence in gold labels")
        nodes = emissions.gather(2, tags.unsqueeze(-1)).squeeze(-1)
        gold = gold + nodes.masked_fill(~mask, 0).sum(1)

        # alpha[b, j] 累加了截至当前位置且以 j 结束的所有合法路径。
        alpha = start + emissions[:, 0]
        for t in range(1, emissions.size(1)):
            scores = torch.logsumexp(alpha.unsqueeze(2) + steps, dim=1) + emissions[:, t]
            alpha = torch.where(mask[:, t, None], scores, alpha)
        log_z = torch.logsumexp(alpha + self.end, dim=1)
        return (log_z - gold).mean()

    @torch.no_grad()
    def decode(self, emissions: Tensor, lengths: Tensor) -> list[list[int]]:
        """按各自的有效长度回溯，只返回正文标签。"""
        mask, start, steps = self._scores(emissions, lengths)
        score = start + emissions[:, 0]
        history = []
        for t in range(1, emissions.size(1)):
            best, prev = (score.unsqueeze(2) + steps).max(dim=1)
            score = torch.where(mask[:, t, None], best + emissions[:, t], score)
            history.append(prev)

        last = (score + self.end).argmax(dim=1).tolist()
        back = torch.stack(history).tolist() if history else []
        paths = []
        for b, length in enumerate(lengths.tolist()):
            path = [last[b]]
            for t in range(length - 2, -1, -1):
                path.append(back[t][b][path[-1]])
            paths.append(path[::-1])
        return paths
