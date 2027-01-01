"""用短序列的所有合法路径核对 CRF，不依赖实现内部的约束矩阵。"""

import unittest
from itertools import pairwise, product

import torch

from crf import CRF


LABELS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"]


@torch.no_grad()
def enumerate_scores(crf, emissions):
    # I-PER 只延续 PER，I-LOC 只延续 LOC。视序列前一位为 O。
    allowed_prev = {2: (1, 2), 4: (3, 4)}
    scores = {}
    for path in product(range(len(LABELS)), repeat=len(emissions)):
        if any(b in allowed_prev and a not in allowed_prev[b] for a, b in pairwise((0,) + path)):
            continue
        score = crf.start[path[0]] + crf.end[path[-1]]
        score += sum(emissions[i, tag] for i, tag in enumerate(path))
        score += sum(crf.transitions[a, b] for a, b in pairwise(path))
        scores[path] = score
    return scores


class CRFTest(unittest.TestCase):
    def test_exhaustive_variable_lengths(self):
        crf = CRF(LABELS).double()
        rng = torch.Generator().manual_seed(42)
        with torch.no_grad():
            for param in crf.parameters():
                param.normal_(generator=rng)
            crf.start[2] = crf.transitions[1, 4] = 500  # 非法路径即使高分也应排除
        x = torch.randn(2, 3, 5, generator=rng, dtype=torch.double, requires_grad=True)
        gold = torch.tensor([[3, 0, 0], [1, 2, 2]])
        lengths = torch.tensor([1, 3])
        paths = crf.decode(x, lengths)
        expected = []
        for i, n in enumerate(lengths.tolist()):
            scores = enumerate_scores(crf, x[i, :n])
            self.assertEqual(tuple(paths[i]), max(scores, key=scores.get))
            log_z = torch.stack(list(scores.values())).logsumexp(0)
            expected.append(log_z - scores[tuple(gold[i, :n].tolist())])

        loss = crf(x, gold, lengths)
        torch.testing.assert_close(loss, torch.stack(expected).mean())
        loss.backward()
        for tensor in (x, *crf.parameters()):
            self.assertTrue(torch.isfinite(tensor.grad).all())
        self.assertEqual(x.grad[0, 1:].count_nonzero().item(), 0)

        changed = x.detach().clone()
        changed[0, 1:, 1] = 1000
        torch.testing.assert_close(crf(changed, gold, lengths), loss)
        self.assertEqual(crf.decode(changed, lengths), paths)

    def test_reject_invalid_gold(self):
        for tags in ([2, 0], [0, 2], [1, 4]):
            with self.subTest(tags=tags), self.assertRaises(ValueError):
                CRF(LABELS)(torch.zeros(1, 2, 5), torch.tensor([tags]), torch.tensor([2]))
