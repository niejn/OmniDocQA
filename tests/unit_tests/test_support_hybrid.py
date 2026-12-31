"""Isolate scope, fusion and reranking using a temporary two-release index."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import support_vectors
from support_search import retrieve


class HybridRetrieval(unittest.TestCase):
    def setUp(self):
        # 中文：只在临时目录创建可控的词频索引。第三页属于另一版本，故意包含相同关键词。
        # English: Create a temporary full-text index. A third page from a different
        # release has the same word. Cleanup removes this test directory on failure too.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.db = sqlite3.connect(self.root / "support-pages.sqlite3")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE VIRTUAL TABLE pages USING fts5(body,product,release,file,page,url)")
        self.db.executemany("INSERT INTO pages VALUES (?, 'Product', ?, 'note.pdf', ?, '')", [
            ("network failure", "1.0", "1"),
            ("cable disconnected", "1.0", "2"),
            ("network failure", "2.0", "3"),
        ])
        self.db.commit()

    def test_independent_dense_candidate_and_reranking(self):
        # 中文：用两个方向相反的向量分离关键词和语义召回，重排需让无相同单词的页胜出。
        # English: Opposite unit vectors separate keyword and semantic matches.
        # Stub scores test plumbing only. Real weights are exercised by the encoder suite.
        def encode(texts):
            return np.array([[1, 0] if t != "network failure" else [-1, 0] for t in texts], np.float32)
        with patch("support_encoders.encode_query", return_value=encode(["network"])[0]), patch(
            "support_encoders.encode", side_effect=encode
        ), patch(
            "support_encoders.rerank", side_effect=lambda q, texts: [float("cable" in t) for t in texts]
        ):
            support_vectors.build_partition(self.db, self.root, "Product", "1.0")
            results = retrieve(self.root, "Product", "1.0", "network")
            self.assertEqual([hit["page"] for hit in results], ["2", "1"])
            self.assertEqual(results.trace["sparse"], 1)
            self.assertEqual(results.trace["dense"], 2)
            self.assertEqual(results.trace["reranked"], 2)
            self.assertLess(results[0]["rrf_score"], results[1]["rrf_score"])
            self.assertEqual(results[0]["dense_score"], 1)
            self.assertEqual(results.trace["engine"], "hybrid")
            self.assertFalse(retrieve(self.root, "Product", "1.0", "ERR-123"))

    def test_unpublished_partition(self):
        # 中文：缺少向量时只报告全文检索。断言失败在 unittest 控制台显示，不修改正式库。
        # English: No published vectors means keyword-only results. unittest reports
        # a failure on the console if the API labels them as hybrid.
        results = retrieve(self.root, "Product", "2.0", "network")
        self.assertEqual(results.trace["engine"], "bm25")
        self.assertEqual(results.trace["reranked"], 0)
        self.assertEqual([item["page"] for item in results], ["3"])

