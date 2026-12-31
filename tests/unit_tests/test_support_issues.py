"""Unit tests for event boundaries and version isolation, with temporary data only."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import support_issues as issues


class Issues(unittest.TestCase):
    def test_msa(self):
        # 中文：编号和级别跨页时仍属于同一事件。失败会在终端指出哪个字段不符。
        # English: Keep severity and actions with a previous-page ID. The console
        # assertion identifies the mismatched field without touching any real manual.
        pages = [
            ("2", "Chapter 2 Event reference\n2\n10 - Disk\n10.1\nWarning\nFailure\n10.2"),
            ("3", "3\nChapter 2 Event reference\nError\nLink lost\nRecommended action:\nCheck cables.\n11 - Online\n11.1\nInfo\nOK"),
        ]
        entries = list(issues._msa(pages))
        self.assertEqual(len(entries), 3)
        self.assertEqual(entries[1][:2], ("2", "10.2"))
        self.assertIn("Check cables.", entries[1][2])
        self.assertNotIn("11 -", entries[1][2])
        self.assertNotIn("10.2", entries[0][2])

    def test_dell(self):
        # 中文：同一行可有多个编号，页眉不能吞掉后续解决步骤。仅使用内存文本。
        # English: Exercise shared row IDs and repeated headers using memory-only text.
        pages = [
            ("1", "Known Issues\nMDT-\n901\nMDT-902\nNetwork\nCheck"),
            ("2", "Table 4. Known issues in PowerStoreOS\nIssue ID\nDescription\nWorkaround\ncable\nPSSL01B-12\nStorage\nFull\nLimitations\nUnrelated"),
        ]
        entries = list(issues._dell(pages))
        self.assertEqual([x[1] for x in entries], ["MDT-901", "MDT-902", "PSSL01B-12"])
        self.assertIn("cable", entries[0][2])
        self.assertEqual(entries[0][2], entries[1][2])
        self.assertNotIn("Unrelated", entries[-1][2])

    def test_scope(self):
        # 中文：在临时目录构造两个版本。固定向量只验证排序管线与去重，不代表模型效果。
        # English: Build two releases in a temporary directory. Fixed vectors test
        # pipeline scope and reuse only. Cleanup removes this test's files on failure too.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = sqlite3.connect(root / "support-pages.sqlite3")
            db.execute("CREATE TABLE pages(product, release, file, url, page, body)")
            db.executemany("INSERT INTO pages VALUES('PowerStore', ?, ?, '', '3', ?)", [
                ("A", "a.pdf", "Known Issues\nMDT-903\nNetwork disconnected\nMDT-905\nStorage failure"),
                ("B", "b.pdf", "Known Issues\nMDT-9030\nNetwork disconnected"),
            ])
            db.commit()
            db.close()
            with patch.object(issues.models, "encode", return_value=np.eye(2, 384, dtype=np.float32)) as encode:
                path = issues.build(root)
                self.assertEqual(path, issues.build(root))
                encode.assert_called_once()
                self.assertEqual(len(encode.call_args.args[0]), 2)
            with patch.object(issues.models, "encode_query", return_value=np.eye(1, 384, dtype=np.float32)[0]):
                hits, trace = issues.issue_candidates(root, "PowerStore", "A", "网络", [], ["network"])
                self.assertEqual((trace["dense"], trace["sparse"]), (2, 1))
                self.assertTrue(all(hit["file"] == "a.pdf" for hit in hits))
                self.assertEqual(issues.issue_candidates(root, "PowerStore", "B", "MDT-903", ["MDT-903"], [])[0], [])
                self.assertIsNone(issues.issue_candidates(root, "PowerStore", "5.x", "网络", [], []))
                self.assertIsNone(issues.issue_candidates(root, "PowerStore", None, "网络", [], []))
                hits, trace = issues.issue_candidates(root, "PowerStore", "B", "网络", [], [])
                self.assertEqual(len(hits), 1)
                self.assertEqual(trace["sparse"], 0)
