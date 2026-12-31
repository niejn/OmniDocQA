"""Contract checks for the manual API. No external services or customer data."""
import json
import os
import sqlite3
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

import support_api


class SupportApiTest(unittest.TestCase):
    def setUp(self):
        # 使用模拟目录、证据与 HTTP 响应。无需密钥或网络，测试结束恢复环境。
        # Use fake reference data and HTTP responses. No keys or network are needed.
        # Cleanup restores process settings even if a check fails.
        self.enterContext(patch.dict(os.environ, {
            "SUPPORT_ENABLE_LLM": "false",
            "SUPPORT_ALLOW_EXTERNAL": "true",
            "SUPPORT_LLM_BASE_URL": "https://example.invalid/v1",
            "SUPPORT_LLM_API_KEY": "test-only",
            "SUPPORT_LLM_MODEL": "fixture",
            "SUPPORT_LLM_TIMEOUT_SECONDS": "90",
            "SUPPORT_LLM_CONTEXT_CHARS": "9000",
        }))
        self.products = [{"name": "PowerStore", "releases": ["2.0.0.0"]}]
        self.catalog = self.enterContext(patch.object(support_api, "catalog", return_value=self.products))
        self.hit = {
            "file": "Dell/fixture.pdf", "page": "16", "url": "https://example.invalid",
            "title": "Fixture manual", "excerpt": "MDT-272231 resolved",
        }
        self.retrieve = self.enterContext(patch.object(support_api, "retrieve", return_value=[self.hit]))
        self.http = self.enterContext(patch.object(httpx, "post"))
        # 隔离初稿的契约测试，复核的失败路径在下方独立验证。
        # Isolate draft contract tests from the separate review request.
        self.review = self.enterContext(patch.object(support_api, "review_answer",
                                                     side_effect=lambda q, draft, hits: draft))
        self.client = self.enterContext(TestClient(support_api.app))
        self.path = "/agent/api/support/ask"
        self.payload = {"product": "PowerStore", "question": "MDT-272231", "release": "2.0.0.0"}

    def test_local_default(self):
        # 先核对产品与证据，再确认本地指导不泄漏内部字段或向外发请求。
        # Verify products and citations before checking internal fields and no network use.
        self.assertEqual(self.client.get("/agent/api/support/products").json(), {"products": self.products})
        data = self.client.post(self.path, json=self.payload).json()
        self.assertEqual(data["status"], "evidence_only")
        self.assertEqual(data["evidence"], [self.hit | {
            "source_url": "", "dense_score": None, "rrf_score": None, "rerank_score": None, "issue_id": None,
        }])
        self.hit["guidance"] = "该问题列于已解决章节。"
        data = self.client.post(self.path, json=self.payload).json()
        self.assertEqual(data["status"], "evidence_only")
        self.assertIn("[1]", data["answer"])
        self.assertNotIn("guidance", data["evidence"][0])
        self.http.assert_not_called()

    def test_review_failure_hides_draft(self):
        # 中文：失败时只返回证据，不能把草稿显示给用户。模拟模型，无需联网。
        # English: A simulated failed review must suppress the draft without network calls.
        self.review.side_effect = lambda *args: None
        with patch.object(support_api, "optional_answer", return_value="unverified draft [1]"):
            data = self.client.post(self.path, json=self.payload).json()
        self.assertEqual(data["verification"], "rejected")
        self.assertEqual(data["status"], "evidence_only")
        self.assertNotIn("unverified draft", data["answer"])

    def test_scope_and_missing_evidence(self):
        # 非法输入或空范围不能扩展到其他资料；索引错误应在测试报告中表现为 503。
        # Invalid or empty scopes must never broaden retrieval. An index error returns 503.
        os.environ["SUPPORT_ENABLE_LLM"] = "true"
        for changes, status in [({"product": "Other"}, 404), ({"question": "  "}, 422)]:
            self.assertEqual(self.client.post(self.path, json=self.payload | changes).status_code, status)
        result = self.client.post(self.path, json=self.payload | {"release": "9.9"}).json()
        self.assertEqual(result["status"], "no_evidence")
        self.retrieve.assert_not_called()
        self.retrieve.return_value = []
        self.assertEqual(self.client.post(self.path, json=self.payload).json()["status"], "no_evidence")
        self.retrieve.side_effect = sqlite3.OperationalError("internal fixture error")
        response = self.client.post(self.path, json=self.payload)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("internal fixture", response.text)
        self.http.assert_not_called()

    def test_opt_in_and_fallback(self):
        # 显式开启后，只接受有效引用；风险操作、错误编号、超时均需退回本地证据。
        # Even when enabled, unsafe actions, invalid citations and timeouts fall back
        # to local evidence. A failing assertion appears in the unittest report.
        os.environ["SUPPORT_ENABLE_LLM"] = "true"
        for q in ["怎么重启设备？", "password: test-only"]:
            self.client.post(self.path, json=self.payload | {"question": q})
        self.http.assert_not_called()
        for answer, mode in [("已解决 [1]", "llm"), ("重启 [1]", "local"),
                             ("未知 [2]", "local"), ("无引用", "local")]:
            self.http.return_value.json.return_value = {"choices": [{"message": {"content": answer}}]}
            self.assertEqual(self.client.post(self.path, json=self.payload).json()["mode"], mode)
        self.http.side_effect = httpx.ReadTimeout("timeout")
        self.assertEqual(self.client.post(self.path, json=self.payload).json()["mode"], "local")

    def test_search_never_generates(self):
        # 纯检索必须忽略模型开关与预写答案，原文链接可见，长上下文不出现在浏览器。
        # Search bypasses both answer paths. Check that local source links, but not
        # model-only context, reach the browser. No requests leave the test process.
        os.environ["SUPPORT_ENABLE_LLM"] = "true"
        self.hit.update(guidance="本地预写答案", context="hidden", source_url="/local/manual")
        response = self.client.post(self.path, json=self.payload | {"mode": "search"})
        self.assertEqual(response.json()["status"], "evidence_only")
        self.assertNotIn("本地预写答案", response.text)
        self.assertNotIn("hidden", response.text)
        self.assertEqual(response.json()["evidence"][0]["source_url"], "/local/manual")
        self.assertEqual(self.client.post(self.path, json=self.payload | {"mode": "invalid"}).status_code, 422)
        self.http.assert_not_called()

    def test_verified_model_first_and_local_fallback(self):
        # 先检查结构化引用和所有候选，再尝试错引、捏造版本和半截回复。
        # Verify all candidates are sent, then exercise bad quotes, invented versions
        # and truncated replies. The unittest output reports any failure. The fixture
        # is rebuilt for each case so no settings or results persist.
        os.environ["SUPPORT_ENABLE_LLM"] = "true"
        self.hit.update(guidance="本地摘要", context="Full text of the release note.")
        other = self.hit | {"excerpt": "Second manual", "context": "Other verified context"}
        self.retrieve.return_value = [self.hit, other]
        def ask(content, reason="stop"):
            choice = {"message": {"content": content}, "finish_reason": reason}
            self.http.return_value.json.return_value = {"choices": [choice]}
            return self.client.post(self.path, json=self.payload).json()
        part = {"text": "文档 [1] 标记为已解决。", "sources": [
            {"id": 1, "quote": "MDT-272231 resolved"}, {"id": 2, "quote": "Other verified context"},
        ]}
        data = ask(json.dumps({"parts": [part]}))
        self.assertEqual(data["mode"], "llm")
        self.assertEqual(data["answer"], "文档 [1] 标记为已解决。 [2]")
        material = self.http.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertIn("Full text of the release note.", material)
        self.assertIn("Other verified context", material)
        self.assertNotIn("本地摘要", material)
        part["sources"][1]["quote"] = "Fabricated"
        self.assertEqual(ask(json.dumps({"parts": [part]}))["status"], "evidence_only")
        self.assertEqual(ask("根据 [1] 已解决。")["mode"], "llm")
        self.assertEqual(ask("3.6.1.2 已解决 [1]")["mode"], "local")
        self.assertEqual(ask("默认保留 77 天 [1]")["mode"], "local")
        self.assertEqual(ask("已解决 [1]", "length")["mode"], "local")
        self.assertEqual(ask("未核实 [0]")["mode"], "local")
    def test_loopback_model_limits_and_no_external_keyless_calls(self):
        # 本机服务可不使用密钥。检查总正文长度和超时，确保换成公网地址时拒绝无密钥请求。
        # Mock the local model to check timeout and text limits. Switching to a remote
        # address must disable keyless requests. unittest restores the environment.
        os.environ.update(
            SUPPORT_ENABLE_LLM="true", SUPPORT_LLM_BASE_URL="http://127.0.0.1:8080/v1",
            SUPPORT_LLM_API_KEY="", SUPPORT_LLM_CONTEXT_CHARS="1000", SUPPORT_LLM_TIMEOUT_SECONDS="32",
        )
        self.hit["context"] = "x" * 4200 + self.hit["excerpt"]
        self.retrieve.return_value = [self.hit, self.hit]
        content = "<think>hidden</think>请参照 [2] 的说明。"
        self.http.return_value.json.return_value = {"choices": [{"message": {"content": content}}]}
        response = self.client.post(self.path, json=self.payload)
        self.assertEqual(response.json()["answer"], "请参照 [2] 的说明。")
        kwargs = self.http.call_args.kwargs
        self.assertNotIn("Authorization", kwargs["headers"])
        self.assertEqual(kwargs["timeout"].read, 32)
        self.assertFalse(kwargs["json"]["chat_template_kwargs"]["enable_thinking"])
        docs = json.loads(kwargs["json"]["messages"][1]["content"])["evidence"]
        self.assertEqual(len(docs), 2)
        self.assertLessEqual(sum(len(d["text"]) for d in docs), 1000)
        self.assertTrue(all(self.hit["excerpt"] in d["text"] for d in docs))
        os.environ["SUPPORT_LLM_BASE_URL"] = "https://example.invalid/v1"
        self.assertEqual(self.client.post(self.path, json=self.payload).json()["mode"], "local")
        self.http.assert_called_once()

    def test_rewrite_only_after_chinese_miss(self):
        # 原问题无结果才翻译。检查第二次检索仍用原产品和版本，不会放宽范围。
        # Translate only after a miss. Assert the same product and release are used
        # twice. Neither a missing external opt-in nor a search-only request may send.
        os.environ.update(SUPPORT_ENABLE_LLM="true", SUPPORT_ALLOW_EXTERNAL="false")
        request = self.payload | {"question": "怎样查找容量？"}
        self.retrieve.return_value = []
        self.client.post(self.path, json=request)
        self.client.post(self.path, json=request | {"mode": "search"})
        self.http.assert_not_called()
        os.environ["SUPPORT_ALLOW_EXTERNAL"] = "true"
        self.client.post(self.path, json=request | {"mode": "search"})
        for q in ("版本三怎么查", "型号有哪些", "6.3", "PowerStore 如何使用？", "重启设备", "请查看密钥"):
            self.client.post(self.path, json=request | {"question": q})
        self.http.assert_not_called()
        self.retrieve.reset_mock()
        self.retrieve.side_effect = [[], [self.hit]]
        self.http.return_value.json.side_effect = [
            {"choices": [{"message": {"content": "Storage Capacity"}}]},
            {"choices": [{"message": {"content": "请查看容量 [1]。"}}]},
        ]
        result = self.client.post(self.path, json=request).json()
        self.assertEqual(result["mode"], "llm")
        first, second = self.retrieve.call_args_list
        self.assertEqual(first.args[:3], second.args[:3])
        self.assertEqual(second.args[-1], "storage capacity")
        self.assertIn(request["question"], self.http.call_args.kwargs["json"]["messages"][1]["content"])

    def test_rewrite_rejects_untrusted_output(self):
        # 禁止模型添加版本、编号、检索操作符或超长查询，失败保留空结果。
        # Invalid model output must not trigger another search. Test failures
        # appear in unittest output, without writing any files or external data.
        os.environ["SUPPORT_ENABLE_LLM"] = "true"
        self.retrieve.return_value = []
        for phrase in ["2.0.0.0", "capacity OR *", "storage capacity too many words", "UNKNOWN", "delete volumes"]:
            self.retrieve.reset_mock()
            self.http.return_value.json.return_value = {"choices": [{"message": {"content": phrase}}]}
            request = self.payload | {"question": "如何查看容量"}
            self.assertEqual(self.client.post(self.path, json=request).json()["status"], "no_evidence")
            self.retrieve.assert_called_once()
