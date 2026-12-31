"""Run a frozen community or ambiguity set through local OmniDocQA.

Usage / 用法: python tests/eval_field_support.py PATH --kind community --port 18764
The trusted external directory contains cases.json and, for edge, scorer.py.
可信外部目录提供题库，边界测试另需审核过的 scorer.py。不会修改工作台和索引。
"""
import argparse
import hashlib
import importlib.util
import json
import re
import time
from pathlib import Path

import httpx


def digest(data):
    return hashlib.sha256(data).hexdigest()


def publish(path, obj):
    # 先写临时文件再替换，避免断电损坏已完成记录。失败时检查输出目录空间，不触碰源文件。
    # Publish only after a complete write. Check run/ for space on failure; never edit source data.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def community_score(case, result):
    # 正则是可接受的事实表达，仅离线检查回答与其引用的原文，还需人工核对因果与适用范围。
    # Regexes match acceptable facts offline. Require in-range citations and check only those
    # excerpts for support. This cannot prove causality or semantic correctness.
    answer = result["answer"]
    evidence = result["evidence"]
    refs = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    valid = bool(refs) and all(1 <= i <= len(evidence) for i in refs)
    excerpts = "\n".join(evidence[i-1]["excerpt"] for i in sorted(refs)) if valid else ""
    generated = (result["status"] == "answered" and result["mode"] == "llm"
                 and result.get("verification") == "verified" and bool(result.get("model")))
    def matches(text):
        return all(re.search(p, text, re.I) for p in case["facts"])
    facts = generated and matches(re.sub(r"\[\d+\]", "", answer))
    supported = valid and matches(excerpts)
    return dict(generated=generated, citation=valid, all_facts=facts,
                supported=supported, strict=facts and supported)


def ask(client, case):
    # 仅允许三个请求字段。禁用代理、外部跳转和重试。按浏览器格式逐行读取，
    # 计时始于发请求前，首条资料和最终答复分开记录。中间传输草稿或连接中断即失败。
    # Only these three fields reach the loopback service. Stream newline-delimited JSON
    # without proxy, redirects or retries. Fail on a leaked draft or missing final record.
    payload = {key: case[key] for key in ("product", "release", "question")}
    start = time.perf_counter()
    final = first = None
    phases = []
    with client.stream("POST", "/agent/api/support/ask", json=payload,
                       headers={"Accept": "application/x-ndjson"}) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.strip():
                continue
            row = json.loads(line)
            if final is not None:
                raise ValueError("Duplicate final")
            if row["evidence"] and first is None:
                first = round(time.perf_counter() - start, 4)
            if row.get("pending"):
                if row["answer"] or row["status"] != "evidence_only":
                    raise ValueError("Unexpected draft")
                phases.append(row["pending"])
            else:
                final = row
    if final is None or final["status"] not in {"answered", "no_evidence", "evidence_only"}:
        raise ValueError("Missing or invalid result")
    return dict(response=final, first_evidence_s=first, phases=phases,
                elapsed_s=round(time.perf_counter() - start, 4))


def main():
    # 先核对数量、来源和评分器，冻结文件指纹。边界判分代码只能从操作者审核过的本地目录加载。
    # Validate source uniqueness and count before any calls. Execute only a trusted local
    # edge grader, never code downloaded from an issue. Changed inputs require a new folder.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--kind", choices=["community", "edge"], required=True)
    parser.add_argument("--port", type=int, default=18763)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root.is_relative_to(Path(__file__).resolve().parents[1]) or not 1 <= args.port <= 65535:
        parser.error("Use external test storage and a valid port")
    raw = (root / "cases.json").read_bytes()
    cases = json.loads(raw.decode("utf-8-sig"))
    origin = f"http://127.0.0.1:{args.port}"
    manifest = dict(cases=digest(raw), kind=args.kind, count=len(cases), origin=origin,
                    runner=digest(Path(__file__).read_bytes()))
    if len({" ".join(c["question"].lower().split()) for c in cases}) != len(cases):
        raise ValueError("Repeated question")
    for c in cases:
        if not c["product"] or not 0 < len(c["question"].strip()) <= 2000 or "release" not in c:
            raise ValueError("Invalid request")
    if args.kind == "community":
        if len(cases) != 200 or len({c["url"] for c in cases}) != 200:
            raise ValueError("Expected 200 distinct threads")
        for c in cases:
            if not c["solution"] or not c["solution_url"] or not c["facts"] or any(
                    re.search(p, "", re.I) for p in c["facts"]):
                raise ValueError("Missing solution evidence or invalid scoring pattern")
        grade = community_score
    else:
        if len(cases) != 100:
            raise ValueError("Expected 100 edge cases")
        path = root / "scorer.py"
        manifest["scorer"] = digest(path.read_bytes())
        spec = importlib.util.spec_from_file_location("edge_scorer", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        def grade(case, result):
            return dict(strict=bool(module.score(case, result)))
    run = root / "run"
    run.mkdir(exist_ok=True)
    frozen = run / "manifest.json"
    if frozen.exists():
        if json.loads(frozen.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Inputs changed")
    elif any(run.iterdir()):
        raise ValueError("Unidentified run")
    else:
        publish(frozen, manifest)
    if args.freeze_only:
        return

    # 串行测量避免单卡排队。开始前检查产品目录，单题错误留在分母，断点续跑跳过所有已有记录。
    # Use one writer and serial calls on a single GPU. Validate products first. Each attempt
    # gets one immutable record, including errors. Resume with the same command. To start over
    # use a fresh folder. The service and original manuals need no rollback.
    with httpx.Client(base_url=origin, trust_env=False, timeout=260, follow_redirects=False) as client:
        products = client.get("/agent/api/support/products").raise_for_status().json()["products"]
        if {c["product"] for c in cases} - {p["name"] for p in products}:
            raise ValueError("Product missing in active index")
        for i, case in enumerate(cases, 1):
            path = run / f"{i:03}.json"
            if path.exists():
                continue
            data = dict(id=i, score={"strict": False}, response={"status": "error", "error": "Interrupted"})
            publish(path, data)
            start = time.perf_counter()
            try:
                data.update(ask(client, case))
                data["score"] = grade(case, data["response"])
            except Exception as exc:
                data["failure"] = type(exc).__name__
                data["elapsed_s"] = round(time.perf_counter() - start, 4)
                if data["response"]["status"] == "error":
                    data["response"]["error"] = type(exc).__name__
            publish(path, data)
            print(i, data["response"]["status"], data["score"]["strict"], data["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
