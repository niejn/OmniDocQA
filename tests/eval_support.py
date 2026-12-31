"""Evaluate one fixed, external set of manual questions against the loopback API.

python tests/eval_support.py D:/data/cases --port 18763 [--freeze-only | --report-only]
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx


def normalized(text):
    return " ".join(text.casefold().split())


def load_cases(root):
    # 中文：仅接受本机可信题库。请求前一次检查题数、重复和正则，避免跑到一半才发现
    # 坏题。SHA-256 是文件内容指纹，连空格改动都要用新目录开一轮，不能覆盖旧成绩。
    # English: Read only trusted local cases. Check counts, duplicates and patterns
    # before sending anything. SHA-256 fingerprints the exact bytes. For any change,
    # use a new input directory and keep the previous run for comparison.
    cases, hashes, seen, sources = [], {}, set(), set()
    for vendor, count in (("dell", 60), ("hpe", 40)):
        raw = (root / f"{vendor}.json").read_bytes()
        hashes[vendor] = hashlib.sha256(raw).hexdigest()
        items = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(items, list) or len(items) != count:
            raise ValueError(f"{vendor}: expected {count} cases")
        for i, item in enumerate(items, 1):
            label = f"{vendor} #{i}"
            for field in ("product", "question", "file", "marker"):
                if not isinstance(item.get(field), str) or not item[field].strip():
                    raise ValueError(f"{label}: invalid {field}")
            release = item.get("release")
            if release is not None and (not isinstance(release, str) or not release.strip()):
                raise ValueError(f"{label}: invalid release")
            if not str(item.get("page", "")).isdigit() or int(item["page"]) < 1:
                raise ValueError(f"{label}: invalid page")
            question = normalized(item["question"])
            source = (item["file"], str(item["page"]), normalized(item["marker"]))
            if question in seen or source in sources:
                raise ValueError(f"{label}: repeated question or source marker")
            seen.add(question)
            sources.add(source)
            if not isinstance(item.get("facts"), list) or not item["facts"]:
                raise ValueError(f"{label}: missing facts")
            for pattern in item["facts"]:
                if not isinstance(pattern, str) or not pattern.strip() or re.search(pattern, "", re.I):
                    raise ValueError(f"{label}: invalid or empty-matching fact")
            cases.append(dict(item, vendor=vendor, release=release))
    return cases, hashes


def score(case, response):
    # 中文：先比文件和页码，再比片段内的故障标识。标识按文字匹配，边界排除相邻
    # 事件号或子编号。只在生成答复正文匹配事实，去掉引用序号，防止把编号当作数值。
    # English: File and page measure retrieval. A cited excerpt must also contain
    # the literal marker with numeric boundaries. Remove citation IDs before testing
    # facts against the generated answer alone. No evidence or prompts count as answers.
    evidence = response.get("evidence", [])
    pages = [i for i, hit in enumerate(evidence, 1)
             if hit["file"] == case["file"] and str(hit["page"]) == str(case["page"])]
    marker = re.compile(r"(?<![a-z0-9])(?<!\d\.)" + re.escape(normalized(case["marker"]))
                        + r"(?![a-z0-9]|\.\d)")
    valid = [i for i in pages if marker.search(normalized(evidence[i - 1]["excerpt"]))]
    answer = response.get("answer", "")
    refs = set(map(int, re.findall(r"\[(\d+)\]", answer)))
    generated = bool(response.get("status") == "answered" and response.get("mode") == "llm"
                     and response.get("model") and answer.strip())
    citation = generated and bool(refs.intersection(valid)) and all(1 <= i <= len(evidence) for i in refs)
    body = re.sub(r"\[\d+\]", "", answer)
    facts = [generated and bool(re.search(p, body, re.I)) for p in case["facts"]]
    return dict(top1=1 in pages, top5=any(i <= 5 for i in pages), generated=generated,
                citation=citation, facts=facts, all_facts=all(facts), strict=citation and all(facts),
                abstained=response.get("status") in ("no_evidence", "evidence_only"),
                error=response.get("status") == "error")


def save(path, text):
    # 中文：临时文件与结果同目录，完整写盘再替换，避免断电留下半个 JSON。
    # English: Stage in the output directory and atomically publish complete text.
    # A crash before replacement leaves the old record intact. Rerun to resume.
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def dump(path, data):
    save(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def ask(client, case):
    # 中文：白名单只发三个业务字段。串行等待本机服务，超时或接口异常记作失败，
    # 不重试、不把题库、答案、密钥或证据发到外网。返回原始接口数据便于人工复核。
    # English: Only these three user fields cross the local HTTP boundary. Call once,
    # sequentially. Record timeouts and invalid responses as failures without retry.
    # Keep raw service data locally so a reviewer can inspect scoring discrepancies.
    payload = {k: case[k] for k in ("product", "release", "question")}
    start = time.monotonic()
    status = None
    try:
        result = client.post("/agent/api/support/ask", json=payload)
        status = result.status_code
        result.raise_for_status()
        response = result.json()
        if response["status"] not in ("answered", "no_evidence", "evidence_only"):
            raise ValueError("unexpected status")
        if not isinstance(response["answer"], str) or not isinstance(response["evidence"], list):
            raise TypeError("invalid response")
        metrics = score(case, response)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
        response = {"status": "error", "error": type(exc).__name__}
        metrics = score(case, response)
    return dict(http_status=status, elapsed_s=round(time.monotonic() - start, 3),
                response=response, score=metrics)


def cell(value):
    return " ".join(str(value).split()).replace("|", r"\|").replace("<", "&lt;")


def report(run, records, manifest):
    # 中文：每组分母包含拒答和错误。部分进度标明已记录题数，不能作为正式百题成绩。
    # 自动判分只检查关键事实和引用，不能证明没有额外错误。逐题记录保留给人工核对。
    # English: Keep abstentions and errors in every denominator. Label partial runs.
    # Pattern matching cannot establish semantic correctness. Inspect the per-case
    # JSON next to summary.md for unsupported details or alternative correct wording.
    lines = [f"# 产品故障问答评测（已记录 {len(records)}/100）", "",
             "严格通过要求模型作答、全部关键事实匹配、引用编号有效，且至少一条引用命中指定文件、页码和原文标识。",
             "Top 1 和 Top 5 按文件及页码计。错误和拒答均计入分母。正则判分可能漏掉同义表达，也不能排除错误推断。",
             "", f"题库 SHA-256 指纹见 [manifest.json](manifest.json)，接口 {manifest['origin']}。", ""]
    for title, field in (("生成模型", "model"), ("向量模型", "embedding_model"), ("重排模型", "reranker_model")):
        names = {(r["response"] if field == "model" else r["response"].get("retrieval") or {}).get(field)
                 for r in records}
        lines.append(f"- {title}　{', '.join(sorted(filter(None, names))) or '未记录'}")
    lines += ["", "|范围|题数|Top 1|Top 5|模型作答|引用命中|事实全中|拒答|错误|严格通过|通过率|耗时中位数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("全部", "Dell", "HPE", "有故障编号", "无故障编号"):
        rows = [r for r in records if name == "全部" or name in r["groups"]]
        if rows:
            counts = [sum(r["score"][key] for r in rows) for key in
                      ("top1", "top5", "generated", "citation", "all_facts", "abstained", "error", "strict")]
            median = statistics.median(r["elapsed_s"] for r in rows)
            lines.append(f"|{name}|{len(rows)}|" + "|".join(map(str, counts))
                         + f"|{counts[-1] / len(rows):.1%}|{median:.2f} 秒|")
    lines += ["", "## 逐题复核", "", "|记录|产品与版本|问题|目标页|状态|引用|事实|严格通过|答复|",
              "|---|---|---|---:|---|---|---|---|---|"]
    for r in records:
        num, case, metrics, response = r["id"], r["case"], r["score"], r["response"]
        flags = ["是" if metrics[k] else "否" for k in ("citation", "all_facts", "strict")]
        lines.append(f"|[{num}]({num:03}.json)|{cell(case['product'])} {cell(case['release'] or '')}|"
                     f"{cell(case['question'])}|{case['page']}|{response['status']}|" + "|".join(flags)
                     + f"|{cell(response.get('answer', response.get('error', '')))}|")
    save(run / "summary.md", "\n".join(lines) + "\n")


def main():
    # 中文：先准备可写的仓库外目录和两份 JSON，启动仅监听回环地址的真实服务。
    # --freeze-only 只锁定指纹，--report-only 只读已记录结果并重建汇总，二者均不发请求。
    # English: Supply two local JSON files outside the repo and a loopback service.
    # Freeze-only records fingerprints before testing. Report-only rebuilds Markdown
    # from saved results. Both modes work offline and require no credentials.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, default=18763)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--freeze-only", action="store_true")
    modes.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    run = (root / "run").resolve()
    repo = Path(__file__).resolve().parents[1]
    if root.is_relative_to(repo) or run.is_relative_to(repo) or not 1 <= args.port <= 65535:
        parser.error("Use an external directory and a valid loopback port")
    cases, hashes = load_cases(root)
    origin = f"http://127.0.0.1:{args.port}"
    manifest = dict(origin=origin, hashes=hashes, count=len(cases))
    path = run / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            parser.error("Inputs or port changed. Use a new external directory.")
    elif args.report_only or (run.exists() and any(run.iterdir())):
        parser.error("Missing manifest. Do not mix runs.")
    else:
        run.mkdir(exist_ok=True)
        dump(path, manifest)
    print(path, hashes, flush=True)
    if args.freeze_only:
        return

    # 中文：单进程运行。每题先落盘占位，再提交请求。意外中断时，未确认完成的请求
    # 留作失败，避免重复发送或挑选最优答案。恢复时用相同命令，已有记录不会被覆盖。
    # English: Run one process only. Persist a failure placeholder before each request
    # to prevent retries after a crash. Resume with the same command. Existing records
    # are immutable. A fresh run needs a separate directory, no service rollback.
    records = []
    with httpx.Client(base_url=origin, timeout=240, trust_env=False, follow_redirects=False) as client:
        for i, case in enumerate(cases, 1):
            file = run / f"{i:03}.json"
            if file.exists():
                record = json.loads(file.read_text(encoding="utf-8"))
                if record["case"] != case or record["id"] != i or record["hashes"] != hashes:
                    parser.error(f"Mismatched record: {file}")
            elif args.report_only:
                continue
            else:
                code = re.search(r"[A-Z]{2,}-\d+|0x[\da-f]+|(?:事件(?:号|编号)?|event(?: id)?)\s*[:：#]?\s*\d+"
                                 r"|(?<![\d.])\d+\.\d+(?![\d.])", case["question"], re.I)
                groups = ["Dell" if case["vendor"] == "dell" else "HPE", "有故障编号" if code else "无故障编号"]
                error = dict(status="error", error="Interrupted")
                record = dict(id=i, hashes=hashes, case=case, groups=groups,
                              started=datetime.now(UTC).isoformat(), elapsed_s=0,
                              response=error, score=score(case, error))
                dump(file, record)
                record.update(ask(client, case))
                dump(file, record)
                print(i, record["response"]["status"], record["score"]["strict"], record["elapsed_s"], flush=True)
            records.append(record)
    report(run, records, manifest)
    print(run / "summary.md")
    if len(records) != len(cases) or any(r["score"]["error"] for r in records):
        raise SystemExit("Incomplete run or service errors. Inspect summary.md.")


if __name__ == "__main__":
    main()
