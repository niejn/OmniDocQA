"""Offline scope and integrity checks using a temporary, synthetic manual."""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.search_support_reference import build, search


class ReferenceTest(unittest.TestCase):
    def test_scope_and_rollback(self):
        # 中文：在临时目录模拟两个版本，无需网络或凭据。退出时自动清理文件。
        # English: Use two temporary releases without network access or credentials.
        # The context manager removes the files even after an assertion failure.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            rows = []
            for version in ["1.0", "1.1"]:
                file = root / f"{version}.md"
                file.write_bytes(b"case-001")
                body = b"[Page 1]\ncase-001"
                Path(str(file) + ".txt").write_bytes(body)
                rows.append({
                    "product": "Demo", "release": version, "pages": 1,
                    "file": file.name, "url": "https://example.org/",
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                    "text_sha256": hashlib.sha256(body).hexdigest(),
                })
            (root / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")

            # 中文：内存索引只允许指定范围，模拟文本被修改后重建失败，旧结果仍须可查。
            # English: Check scope in memory, then corrupt the export. A failed rebuild
            # must preserve the previous index. Test failures appear in the test runner.
            db = sqlite3.connect(":memory:")
            self.addCleanup(db.close)
            build(db, root)
            hits = search(db, "Demo", "1.0", "case-001", 3)
            self.assertEqual([hit[1] for hit in hits], ["1.0"])
            self.assertFalse(search(db, "Demo", "1.2", "case-001", 3))
            self.assertFalse(search(db, "Other", None, "case-001", 3))
            (root / "1.1.md.txt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                build(db, root)
            self.assertEqual(len(search(db, "Demo", None, "case-001", 3)), 2)

            # 中文：全文索引会忽略标点。只允许完整事件号，详情见单元测试输出。
            # English: Full-text search ignores punctuation. Only the exact event
            # should survive. The unit test report lists any unexpected matches.
            db.executemany(
                "INSERT INTO pages(body,product) VALUES (?, 'Events')",
                [(code,) for code in ("6.3", "6-3", "6 3", "6.3.1", "16.3")],
            )
            self.assertEqual(len(search(db, "Events", None, "6.3", 5)), 1)

