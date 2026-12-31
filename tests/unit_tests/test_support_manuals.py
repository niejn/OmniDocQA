"""Offline regression coverage for the manual service, with no model credentials."""
import hashlib
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.server import app
from scripts.search_support_reference import build
from support_sources import source_id


class ManualService(unittest.TestCase):
    def setUp(self):
        # 中文：只在临时目录模拟两版 PDF 与一个网页。退出时自动清理，不读写实际手册。
        # English: Use two synthetic PDF revisions and an HTML fixture. Cleanup
        # removes only temporary files. No model, account or service is needed.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        rows = []
        for file, release, text in [
            ("a.pdf", "2.0.0.0", "[Page 1]\nResolved Issues\nMDT-247447\nHardware notice\nMDT-272231\nOther"),
            ("b.pdf", "2.0.1.1", "[Page 1]\nKnown Issues\nMDT-2474470\nOther"),
            ("a.html", "", "Event 6.3 Warning. Test only."),
        ]:
            content = b"%PDF-test" if file.endswith(".pdf") else b"<script>untrusted()</script>"
            (self.root / file).write_bytes(content)
            (self.root / (file + ".txt")).write_bytes(text.encode())
            rows.append(dict(product="PowerStore", release=release, file=file, pages=1,
                             sha256=hashlib.sha256(content).hexdigest(),
                             text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                             url="https://example.org/"))
        (self.root / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
        db = sqlite3.connect(self.root / "support-pages.sqlite3")
        try:
            build(db, self.root)
        finally:
            db.close()
        env = patch.dict(os.environ, SUPPORT_REFERENCE_DIR=str(self.root), SUPPORT_ENABLE_LLM="false")
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def ask(self, question, release=None):
        return self.client.post("/agent/api/support/ask", json=dict(
            product="PowerStore", release=release, question=question, mode="search"
        )).json()

    def test_version_and_issue_scope(self):
        # 中文：同号不同版本和同页相邻行不能混用。失败时 unittest 会列出首个不符断言。
        # English: Scope the issue to a release and a single table row. unittest
        # prints the first mismatched assertion without altering the source data.
        answer = self.ask("PowerStoreOS 2.0.0.0 的 MDT-247447 如何处理？")
        self.assertEqual(len(answer["evidence"]), 1)
        excerpt = answer["evidence"][0]["excerpt"]
        self.assertIn("Resolved Issues", excerpt)
        self.assertNotIn("MDT-272231", excerpt)
        self.assertEqual(self.ask("MDT-247447", "2.0.1.1")["status"], "no_evidence")
        self.assertEqual(self.ask("版本 2.0.1.1 MDT-247447", "2.0.0.0")["status"], "no_evidence")
        self.assertNotEqual(self.client.post("/agent/api/ask/generate").status_code, 200)

    def test_source_boundaries(self):
        # 中文：验证浏览器分段读取、摘要变更、未登记文件和网页纯文本回退。篡改只影响临时副本。
        # English: Test byte ranges, changed checksums, unlisted files and the
        # plain text view of HTML. Only temporary fixtures are modified.
        path = self.ask("MDT-247447")["evidence"][0]["source_url"]
        self.assertTrue(path.endswith("#page=1"))
        response = self.client.get(path, headers={"Range": "bytes=0-3"})
        self.assertEqual((response.status_code, response.content), (206, b"%PDF"))
        (self.root / "a.pdf").write_bytes(b"changed")
        self.assertEqual(self.client.get(path).status_code, 409)
        self.assertEqual(self.client.get("/agent/api/support/sources/" + source_id("missing")).status_code, 404)
        html = self.client.get(self.ask("事件 6.3")["evidence"][0]["source_url"])
        self.assertTrue(html.headers["content-type"].startswith("text/plain"))
        self.assertNotIn("script", html.text)

