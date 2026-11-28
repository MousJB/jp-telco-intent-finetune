import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate import INVALID, parse_label  # noqa: E402
from generate_data import parse_lines  # noqa: E402
from split_data import apply_review  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_generator_lines_lose_numbering_and_noise(self):
        text = '1. 解約したいです\n- 「圏外のままです」\nHere you go:\n\n```\n2）料金を知りたい'
        self.assertEqual(parse_lines(text), ["解約したいです", "圏外のままです", "料金を知りたい"])

    def test_label_is_found_inside_an_answer(self):
        self.assertEqual(parse_label("=> 解約"), "解約")
        self.assertEqual(parse_label("通信障害（解約ではない）"), "通信障害")
        self.assertEqual(parse_label("わかりません"), INVALID)


class ReviewTest(unittest.TestCase):
    rows = [{"text": t, "label": "解約", "gen": "m"} for t in "abcd"]

    def test_relabel_drop_and_keep(self):
        review = [{"text": "a", "label": "解約", "ok": "その他"},
                  {"text": "b", "label": "解約", "ok": "x"},
                  {"text": "c", "label": "機種変更", "ok": ""}]
        out, relabelled, dropped = apply_review(self.rows, review)
        self.assertEqual([r["label"] for r in out], ["その他", "機種変更", "解約"])
        self.assertEqual((relabelled, dropped), (2, 1))

    def test_unknown_value_is_refused(self):
        with self.assertRaises(ValueError):
            apply_review(self.rows, [{"text": "a", "label": "解約", "ok": "かいやく"}])


if __name__ == "__main__":
    unittest.main()
