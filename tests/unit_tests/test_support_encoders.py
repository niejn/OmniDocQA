"""CPU-only encoder checks. No download, device access, API keys or remote data."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import support_encoders as enc


class EncoderTest(unittest.TestCase):
    def test_empty_batches(self):
        # 空请求不能加载权重。只检查内存中的形状和类型，错误显示在 unittest 输出。
        # Empty batches must not load weights. Shape and type checks are in memory.
        # Assertion errors appear in the unittest output, with no rollback needed.
        empty = enc.encode([])
        self.assertEqual(empty.shape, (0, 384))
        self.assertEqual(empty.dtype, np.float32)
        self.assertEqual(enc.rerank("manual", []), [])

    def test_reject_corruption(self):
        # 临时伪造损坏文件，验证不匹配的摘要会阻止加载。退出时自动清理。
        # Intentionally use invalid bytes in a temporary directory. A hash mismatch
        # must block loading. The fixture is automatically removed on exit.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.bin"
            path.write_bytes(b"not a model")
            with self.assertRaisesRegex(ValueError, "checksum"):
                enc._checked(path, "0" * 64)

    def test_real_models(self):
        # 本地存在权重才运行真实模型；未安装时明确跳过，不偷偷访问网络。
        # Run real inference only with local assets. Missing weights skip this case
        # explicitly instead of silently downloading them or running a fake model.
        for name, (_, files) in enc._MODELS.items():
            folder = enc._root() / name.split("/")[-1]
            if any(not (folder / file).is_file() for file in files):
                self.skipTest(f"Missing local {name}. Run support_encoders.py --download first.")
        # 先验证归一化与语义相似度，再验证交叉编码器按输入顺序逐对打分。
        # Unit vectors allow dot products to measure cosine similarity. Check
        # semantic relevance and pair order without hard-coding hardware-specific scores.
        query = "How do I create a storage volume?"
        docs = ["The weather will be sunny tomorrow.",
                "To create a storage volume, open Storage, select Volumes and click Create."]
        vectors = enc.encode(docs)
        self.assertEqual(vectors.shape, (2, 384))
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
        # 中文问题直接与英文手册向量比较，不用翻译器或词表。若改错查询前缀或分词器，
        # 可在 unittest 控制台看到各语言的失败记录。测试只读本地模型，无需恢复。
        # Compare multilingual queries with English passages directly. No translator
        # or dictionary participates. A failing language appears in unittest output.
        for question in [query, "如何创建一个存储卷？", "¿Cómo crear un volumen de almacenamiento?"]:
            with self.subTest(question=question):
                vector = enc.encode_query(question)
                self.assertEqual(vector.shape, (384,))
                self.assertEqual(vector.dtype, np.float32)
                self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)
                self.assertGreater(vector @ vectors[1], vector @ vectors[0])
                # 直接比较多语言查询与英文候选，重排应保留输入顺序并提高相关项的分数。
                # Compare each language directly with English candidates. Verify
                # score order and scale using local weights only, without translation.
                scores = enc.rerank(question, docs)
                self.assertEqual(len(scores), 2)
                self.assertTrue(all(0 <= score <= 1 for score in scores))
                self.assertGreater(scores[1], scores[0])
