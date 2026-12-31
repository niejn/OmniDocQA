"""Aggregate four completed local runs. 汇总已完成的四组本机评测。
python -X utf8 tests/report_support_field.py D:/code/reference/OmniDocQA-500
No network or models. Reads trusted case/response files. Writes summary.md and details.csv.
只读可信题库和结果，不联网，不运行模型。输出根目录 summary.md、details.csv。
"""
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1]).resolve(strict=True)
read = lambda f: json.loads(f.read_text(encoding="utf-8-sig"))
sets = [("original-eval", "原题 A", 100), ("original-blind-v2", "原题 B", 100),
        ("community", "公开提问", 200), ("edge", "边界", 100)]
labels = {"ambiguous": "模糊描述", "wrong_version": "错误版本", "insufficient": "信息不足"}
entries = []

# 核实计数和序号，漏题或进程中断时停止，防止不完整的评测被误读为成功。服务报错保留在分母。
# Require every record and its original ordinal. Stop before writing if still running.
# HTTP failures remain in the denominator. Never re-submit questions from this script.
for name, group, count in sets:
    folder = root/name
    run = folder/"run"
    assert read(run/"manifest.json")["count"] == count
    cases = read(folder/"cases.json") if (folder/"cases.json").exists() else None
    for i in range(1, count+1):
        f = run/f"{i:03}.json"
        record = read(f)
        case = cases[i-1] if cases else record["case"]
        answer, score = record["response"], record["score"]
        if record["id"] != i or answer.get("error") == "Interrupted":
            raise ValueError(f"Incomplete: {f}")
        status = answer["status"]
        ret = answer.get("retrieval") or {}
        ms = ret.get("timing_ms", {})
        refs = {int(n) for n in re.findall(r"\[(\d+)\]", answer.get("answer", ""))}
        evidence = answer.get("evidence", [])
        cited = [e for n,e in enumerate(evidence, 1) if n in refs]
        reason = ("通过" if score["strict"] else "服务或评分异常" if status == "error" or record.get("failure")
                  else "未正确处理缺失条件" if group == "边界"
                  else "无检索证据" if status == "no_evidence"
                  else "复核拦截" if answer.get("verification") == "rejected"
                  else "仅证据" if status == "evidence_only"
                  else "回答关键事实不全" if not score.get("all_facts")
                  else "引用或证据未通过")
        entries.append(dict(
            编号=len(entries)+1, 分组=group,
            子组=labels[case["category"]] if group == "边界" else case["product"],
            产品=case["product"], 版本=case.get("release") or "", 问题=case["question"],
            来源=case.get("url") or case.get("file",""), 依据=case.get("solution_url") or case.get("marker",""),
            页码=case.get("page",""), 通过=int(score["strict"]), 结果=reason,
            回答状态=status, 核验=answer.get("verification",""), 缓存=int(answer.get("cached",False)),
            端到端秒=record["elapsed_s"], 首条证据秒=record.get("first_evidence_s") or "",
            检索毫秒=ms.get("retrieval",""), 生成毫秒=ms.get("generation",""), 复核毫秒=ms.get("verification",""),
            检索方式=ret.get("engine",""), 重排数=ret.get("reranked",""), 回答=answer.get("answer",""),
            引用文档=" | ".join(f"{e['file']} {e['page']}" for e in cited),
            评分依据=case.get("rationale") or json.dumps(case["facts"], ensure_ascii=False),
            记录=f.relative_to(root).as_posix()))
assert len(entries)==500

# 汇总以所有题为分母。P95 用排序后向上取整的第 95 百分位，表示约 95% 的请求在此时间内完成。
# Aggregate all attempts. P95 is the nearest-rank 95th percentile. Missing first-evidence
# telemetry is never inferred from service timings; only actual streamed evidence is measured.
def stats(rows):
    durations = sorted(r["端到端秒"] for r in rows)
    passed = sum(r["通过"] for r in rows)
    answered = sum(r["回答状态"]=="answered" for r in rows)
    n = len(rows)
    return (f"{passed}/{n} | {passed/n:.1%} | {answered} | {statistics.mean(durations):.3f} | "
            f"{statistics.median(durations):.3f} | {durations[math.ceil(.95*n)-1]:.3f} | {max(durations):.3f}")
lines = ["# OmniDocQA 本机 500 题评测", "", "[逐题结果与来源](details.csv)", "",
         "耗时单位为秒，从发送本机 HTTP 请求到读完最终响应，不含启动、建库和浏览器渲染。P95 表示约 95% 的请求在该时间内完成。", "",
         "|组别|通过数|通过率|返回回答数|平均|中位数|P95|最慢|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
groups = [("原题合计", entries[:200]), ("原题 A",entries[:100]), ("原题 B",entries[100:200]),
          ("公开提问",entries[200:400]), ("边界",entries[400:])]
for sub in dict.fromkeys(r["子组"] for r in entries[200:]):
    groups.append((sub,[r for r in entries[200:] if r["子组"]==sub]))
groups += [("全部任务",entries),("仅实际作答的请求",[r for r in entries if r["回答状态"]=="answered"])]
for label, rows in groups:
    if rows:
        lines.append(f"|{label}| {stats(rows)} |")
lines += ["", "## 判分范围", "",
          "- 原题保留原脚本。要求模型回答、全部关键事实匹配、引用编号有效且引用命中指定文档、页码和故障标记。",
          "- 公开提问使用维护者或社区采纳答复提取的事实规则。要求模型复核通过、所有关键事实在回答与引用节选中均匹配。社区答复不进检索库。",
          "- 边界题按冻结规则检查澄清、证据不足或拒答。正确拒答计为通过。总通过率混合不同任务，不等于真实客户问题解决率。",
          "- 正则可能漏判同义表达，也可能放过错误条件或多余建议。结果仅作自动化评测，不代表逐条人工认证。",
          "- 原题使用单次 JSON，另两组使用逐行 JSON。请求仅含产品、版本和问题，评分条件未发给模型。", "",
          "## 诊断", ""]
for label,rows in [groups[0],groups[3],groups[4]]:
    first = [r["首条证据秒"] for r in rows if r["首条证据秒"]!=""]
    note = f"。{len(first)} 题收到证据，首条证据中位 {statistics.median(first):.3f} 秒" if first else ""
    reasons = "、".join(f"{k} {v}" for k,v in Counter(r["结果"] for r in rows).items())
    lines.append(f"- {label}　{reasons}。命中回答缓存 {sum(r['缓存'] for r in rows)}{note}。")

# 公开问题来自非可信用户，CSV 的公式前缀需转义。输出仅含文本和相对路径，原始 JSON 保留不动。
# Quote spreadsheet formula prefixes from untrusted input. Replace generated outputs only after
# writing temporary files. Recreate reports from raw JSON to recover after disk errors.
def safe(value):
    if isinstance(value,str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value
tmp = root/"details.csv.tmp"
with tmp.open("w",encoding="utf-8-sig",newline="") as out:
    writer = csv.DictWriter(out,fieldnames=list(entries[0]))
    writer.writeheader()
    for row in entries:
        writer.writerow({k:safe(v) for k,v in row.items()})
tmp.replace(root/"details.csv")
tmp = root/"summary.md.tmp"
tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
tmp.replace(root/"summary.md")
print("\n".join(lines))
