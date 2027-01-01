"""Synthetic cases for the standalone V1.2 detector and scoring protocol."""

import unittest

from preview import load_detector, mask, parse_case, score


class PreviewTest(unittest.TestCase):
    def test_unicode_offsets_and_mask(self):
        text, spans = parse_case("+ 📣给{PER|小禾}发{LOC|伦敦}的照片")
        self.assertEqual(text, "📣给小禾发伦敦的照片")
        self.assertEqual(spans, [(2, 4, "PER"), (5, 7, "LOC")])
        self.assertEqual(mask(text, spans), "📣给[PER]发[LOC]的照片")
        self.assertEqual(parse_case("- 楼下等"), ("楼下等", []))
        self.assertEqual(mask("楼下等", []), "楼下等")

    def test_bad_annotations(self):
        for case in ("楼下等", "- ", "+ 空标注", "- 找{PER|小禾}", "+ {PER| }",
                     "+ {PER|}", "+ {PET|点点}", "+ 找{PER|小禾", "+ 找小禾}"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                parse_case(case)

    def test_coverage_is_independent_of_type_and_extra_characters(self):
        person = [(1, 3, "PER")]
        result = score([person, person, person],
                       [person, [(0, 3, "LOC")], [(1, 2, "PER")]])
        self.assertEqual(result["positive"], 3)
        self.assertEqual(result["covered"], 2)
        self.assertEqual(result["exact"], 1)
        self.assertEqual(result["extra_chars"], 1)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 2, 2))
        self.assertAlmostEqual(result["f1"], 1 / 3)

    def test_negative_messages_count_once(self):
        result = score([[], []], [[], [(0, 2, "PER"), (3, 5, "PER")]])
        self.assertEqual((result["negative"], result["flagged"]), (2, 1))
        self.assertEqual((result["covered"], result["exact"], result["fp"]), (0, 0, 2))
        self.assertIsNone(score([[]], [[]])["f1"])

    def test_packaged_checkpoint(self):
        model, vocab = load_detector()
        self.assertFalse(model.training)
        messages = ["小榛也算一个，之前问她的时候她在上课", ""]
        self.assertEqual(model.predict(messages, vocab), [[(0, 2, "PER")], []])


if __name__ == "__main__":
    unittest.main()
