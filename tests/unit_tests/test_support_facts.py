"""Isolated facts from synthetic manual rows, without network or installed models."""
import unittest

from support_facts import exact_fact


def entry(version="3.0", section="Resolved Issues", code="MDT-123"):
    return {
        "issue_id": code, "release": version, "title": f"PowerStore {version} · Release Notes",
        "file": f"{version}.pdf", "page": "12", "url": "https://example.org/manual",
        "excerpt": f"{section}\n{code}\nSample table description",
    }


class ExactFactTests(unittest.TestCase):
    def test_status_and_citations(self):
        # 校验大小写、来源排序与页码。仅使用内存模拟资料，失败详见单元测试报告。
        # Use in-memory examples to check case, original rank and page references.
        # Read unittest failures for details. No files are written or require rollback.
        hits = [entry(code="MDT-1234"), entry(), entry("4.1")]
        for question in ("# MDT-123 属于已解决的问题吗？", "MDT-123 是否已解决？", "Has mdt-123 been resolved?", "Is MDT-123 fixed?"):
            result = exact_fact(question, hits, None)
            self.assertIn("3.0 · Release Notes", result)
            self.assertIn("4.1 · Release Notes", result)
            self.assertIn("第 12 页", result)
            self.assertIn("[2]", result)
            self.assertIn("[3]", result)
            self.assertNotIn("[1]", result)
        self.assertIn("已解决", exact_fact("PowerStore 3.0 中 MDT-123 是否已修复？", [entry()], "3.0"))

        self.assertIn("已解决", exact_fact("请核对 MDT-123 在这个版本是否已解决？", [entry()], "3.0"))

    def test_scope_and_sections(self):
        # 同版冲突、跨版错误或缺少定位信息时必须放弃自动结论。
        # Conflicts in the same release or insufficient source data must abstain.
        q = "MDT-123 解决了吗？"
        known = entry(section="Known Issues")
        self.assertIn("已知问题", exact_fact(q, [known], None))
        self.assertIsNone(exact_fact(q, [known, entry()], None))
        self.assertIsNone(exact_fact(q, [entry()], "3.1"))
        self.assertIsNone(exact_fact("Was MDT-123 fixed in 3.1?", [entry()], "3.0"))
        for change in [
            {"title": "Wrong document"}, {"release": ""}, {"url": ""}, {"file": ""},
            {"issue_id": "MDT-1234"}, {"page": ""}, {"excerpt": "MDT-123\nResolved Issues"},
            {"excerpt": "Resolved Issues\nMDT-1234\nRelated MDT-123"},
            {"excerpt": "Resolved Issues\nMDT-123\nKnown Issues\nMDT-456"},
        ]:
            self.assertIsNone(exact_fact(q, [entry() | change], None))

    def test_excludes_other_intents(self):
        # 复合问题和操作建议不走事实捷径，避免只能回答其中一部分。
        # Reject compound or procedural queries instead of answering only one part.
        for q in [
            "MDT-123", "修复 MDT-123", "如何修复 MDT-123？", "MDT-123 是否已解决，如何验证？",
            "MDT-123 和 MDT-456 解决了吗？", "How do I fix MDT-123?",
            "Is MDT-123 fixed and what is the cause?", "What release fixed MDT-123?",
        ]:
            self.assertIsNone(exact_fact(q, [entry()], None), q)
