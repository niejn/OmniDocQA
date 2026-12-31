"""Offline streaming and invalidation checks / 离线验证分阶段响应及缓存失效。"""
import json
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import support_api as api
import support_cache
import support_llm


class SpeedTests(unittest.TestCase):
    def setUp(self):
        # 用内存资料隔离模型和磁盘，退出时恢复环境。断言失败见 unittest 控制台。
        # Use in-memory sources and mocks. unittest reports failures and restores patches on exit.
        self.enterContext(patch.dict(os.environ, SUPPORT_ENABLE_LLM="true", SUPPORT_ANSWER_CACHE="true",
                                    SUPPORT_LLM_BASE_URL="http://localhost/v1", SUPPORT_LLM_MODEL="test"))
        self.enterContext(patch.object(support_cache, "_entries", support_cache.OrderedDict()))
        self.enterContext(patch.object(api, "catalog", return_value=[{"name": "x", "releases": ["2"]}]))
        self.hit = dict(file="manual.pdf", page="1", url="local", title="manual", excerpt="body", context="a")
        self.enterContext(patch.object(api, "retrieve", return_value=[self.hit]))
        self.generate = self.enterContext(patch.object(api, "optional_answer", return_value="private-draft"))
        self.review = self.enterContext(patch.object(api, "review_answer", return_value="verified [1]"))
        self.client = self.enterContext(TestClient(api.app))
        self.path = "/agent/api/support/ask"
        self.data = {"question": "test", "product": "x"}
        self.headers = {"Accept": "application/x-ndjson"}

    def test_stream(self):
        # 拒绝草稿，确认传输内容没有泄漏，下一次仍重新生成。
        # Reject the draft, inspect all lines for leaks, then confirm a retry generates again.
        self.review.return_value = None
        response = self.client.post(self.path, json=self.data, headers=self.headers)
        self.assertNotIn("private-draft", response.text)
        items = list(map(json.loads, response.text.splitlines()))
        self.assertEqual([i["pending"] for i in items], ["generating", "verifying", None])
        self.assertEqual(items[-1]["verification"], "rejected")
        self.assertTrue(all(i["evidence"] and not i["answer"] for i in items[:-1]))
        self.client.post(self.path, json=self.data)
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual(self.client.post(self.path, json=dict(self.data, product="y"),
                                          headers=self.headers).status_code, 404)

    def test_cache(self):
        # 只有同一模型和相同证据可复用。变更正文、范围或时间后必须重新核验。
        # Require identical model and sources. Changed context, scope or expiry forces a fresh review.
        def cached():
            return self.client.post(self.path, json=self.data).json()["cached"]
        self.assertFalse(cached())
        self.assertTrue(cached())
        self.hit["context"] = "b"
        self.assertFalse(cached())
        self.data["release"] = "2"
        self.assertFalse(cached())
        os.environ["SUPPORT_LLM_MODEL"] = "other"
        self.assertFalse(cached())
        with patch.object(support_cache, "time") as clock:
            clock.monotonic.return_value = 1e12
            self.assertFalse(cached())
        os.environ["SUPPORT_ANSWER_CACHE"] = "false"
        self.assertFalse(cached())

    def test_translation(self):
        # 模型短语只在本地启用时复用，禁用后立即失效。
        # A translated query may only be reused while the local model is enabled.
        with patch.object(support_llm, "_complete", return_value="disk error") as model:
            for _ in range(2):
                self.assertEqual(support_llm.symptom_query("磁盘异常"), "disk error")
            model.assert_called_once()
        os.environ["SUPPORT_ENABLE_LLM"] = "false"
        self.assertIsNone(support_llm.symptom_query("磁盘异常"))
