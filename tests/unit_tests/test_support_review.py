"""Verify review isolation without network requests or a real knowledge base."""
import unittest
from unittest.mock import patch

from support_llm import review_answer


class ReviewTests(unittest.TestCase):
    hits = [{"issue_id": "E-1", "title": "Guide", "excerpt": "Check cable."},
            {"issue_id": "E-2", "title": "Guide", "excerpt": "Unrelated event."}]

    def test_isolation_and_correction(self):
        # 中文：限定引用范围，修订后仍须通过另一轮核验。失败只在 unittest 中报告。
        # English: Only the cited row is reviewed. A revision must pass a fresh review.
        with patch("support_llm._complete", side_effect=["FIX\n检查线缆 [1]", "PASS"]) as call:
            self.assertEqual(review_answer("如何处理", "检查端口 [1]", self.hits), "检查线缆 [1]")
            self.assertNotIn("Unrelated event", call.call_args.args[1])

    def test_invalid_review(self):
        # 中文：超时、引用漂移和数值捏造均应拒绝。使用临时模拟，无文件需恢复。
        # English: Reject timeouts, changed sources and made-up values. No files are written.
        for response in [None, "REJECT", "FIX\n检查线缆 [2]", "FIX\n等待88分钟 [1]"]:
            with patch("support_llm._complete", return_value=response):
                self.assertIsNone(review_answer("如何处理", "检查端口 [1]", self.hits))
        self.assertIsNone(review_answer("如何处理", "混用 [1] [2]", self.hits))
