"""Compare three external eval_support runs without calling a service or editing scores.

python tests/compare_support.py old/run same/run blind/run [--output path/to/comparison.md]
"""

import argparse
import json
import math
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

from eval_support import cell, load_cases, normalized, save, score

LABELS = ("原基线", "新版同题", "新版盲测")
GROUPS = ("有故障编号", "无故障编号")


def read_run(run):
    # 中文：先用原评测器读取上级目录的两份题库，按字节重算 SHA-256 文件指纹。
    # 再查清单和全部 100 份结果，避免混入其他轮次。失败时只报告位置，不泄露题面。
    # English: Recompute the two input fingerprints using the original loader, then
    # check the manifest and exactly 100 numbered records. On any mismatch, stop
    # before publication and identify only the file, not the evaluation content.
    cases, hashes = load_cases(run.parent)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["count"] != 100 or manifest["hashes"] != hashes:
        raise ValueError(f"{run}: manifest mismatch")
    expected = {f"{i:03}.json" for i in range(1, 101)}
    if {p.name for p in run.glob("*.json") if p.stem.isdigit()} != expected:
        raise ValueError(f"{run}: expected exactly 001.json through 100.json")

    # 中文：复用原判分函数核对成绩，只汇总已存分数。中断占位无法证明已完成请求，
    # 必须与真实接口错误区分。旧结果没有 verification 时标成未记录，不能算核验成功。
    # English: Cross-check stored scores with the unmodified scorer. An interrupted
    # placeholder is incomplete, unlike a completed service error. Missing verifier
    # telemetry in historical runs is unknown, not a successful check.
    rows = []
    for i, case in enumerate(cases, 1):
        path = run / f"{i:03}.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["hashes"] != hashes or row["id"] != i or row["case"] != case:
            raise ValueError(f"{path}: record does not match the frozen input")
        response = row["response"]
        if response.get("error") == "Interrupted":
            raise ValueError(f"{path}: unfinished request")
        if response.get("verification") not in (None, "verified", "rejected", "not_run"):
            raise ValueError(f"{path}: unknown verification state")
        if row["score"] != score(case, response):
            raise ValueError(f"{path}: stored score mismatch")
        vendor = "Dell" if case["vendor"] == "dell" else "HPE"
        if row["groups"] not in ([vendor, group] for group in GROUPS):
            raise ValueError(f"{path}: invalid groups")
        if not math.isfinite(row["elapsed_s"]) or row["elapsed_s"] < 0:
            raise ValueError(f"{path}: invalid duration")
        rows.append(row)
    return rows


def check_split(old, same, blind):
    # 中文：前两轮必须同题同序，才可以逐题比较。新题按标识及题面各自去重，不把
    # 版本、文档名或页码拼入键，防止不同版本重复收录同一故障。只检查文字层面重复。
    # English: Require identical ordered inputs for paired comparisons. Check both
    # question text and marker independently across releases, ignoring case, width
    # and whitespace. This cannot detect paraphrases with different identifiers.
    for before, after in zip(old, same, strict=True):
        if any(before[key] != after[key] for key in ("hashes", "case", "groups")):
            raise ValueError(f"Unpaired record {before['id']}")
    for field in ("marker", "question"):
        seen = {}
        for dataset, rows in (("old", old), ("blind", blind)):
            for row in rows:
                key = normalized(unicodedata.normalize("NFKC", row["case"][field])).replace(" ", "")
                current = (dataset, row["id"])
                if key in seen:
                    raise ValueError(f"Repeated {field}: {seen[key]} and {current}")
                seen[key] = current


def models(items):
    counts = Counter(item or "未记录" for item in items)
    return "、".join(f"{cell(name)}（{count}）" for name, count in counts.most_common())


def render(old, same, blind):
    # 中文：每轮分母固定为全部记录。分组直接使用出题时的标签，保留拒答与错误。
    # 只有旧题前后比较使用百分点差，盲测是不同样本，无法单独归因到某个模型。
    # English: Keep abstentions and errors in each denominator. Reuse stored group
    # labels. Percentage-point differences are paired only on the old questions.
    # A different blind set cannot isolate the causal effect of a model change.
    check_split(old, same, blind)
    runs = list(zip(LABELS, (old, same, blind), strict=True))
    lines = [
        "# 产品故障问答对比", "",
        "严格通过要求模型作答、全部关键事实匹配、引用编号有效，且至少一条引用命中指定文件、页码和标识。",
        "所有比例都保留拒答与错误。自动匹配会漏掉部分同义表达，也无法排除额外错误。",
        "两次同题测试已核对题库指纹、顺序与分组。新题与原题的故障标识及题面无文字重复。",
        "新题用于观察独立样本表现，不能把两套题的分差直接归因于模型。", "",
        "## 严格准确率", "",
        "|范围|原基线|新版同题|同题变化|新版盲测|", "|---|---:|---:|---:|---:|",
    ]
    for group in ("全部", *GROUPS, "Dell", "HPE"):
        cells, rates = [], []
        for _, rows in runs:
            subset = [r for r in rows if group == "全部" or group in r["groups"]]
            n = len(subset)
            hits = sum(r["score"]["strict"] for r in subset)
            rates.append(hits / n if n else None)
            cells.append(f"{hits}/{n}（{hits/n:.1%}）" if n else "无样本")
        delta = "无样本" if rates[0] is None else f"{100*(rates[1]-rates[0]):+.1f} 个百分点"
        lines.append(f"|{group}|{cells[0]}|{cells[1]}|{delta}|{cells[2]}|")

    # 中文：按题号定位由失败转通过和由通过转失败的项目。保留两个方向，防止净变化
    # 掩盖倒退。耗时为各请求的实际秒数，P95 按排序后第 95 个值统计，包含失败请求。
    # English: Show gains and regressions separately by record ID. Request durations
    # include failures. P95 is the 95th sorted value in each 100-request series.
    changes = {"改善": [], "倒退": []}
    for before, after in zip(old, same, strict=True):
        if before["score"]["strict"] != after["score"]["strict"]:
            changes["改善" if after["score"]["strict"] else "倒退"].append(f"{before['id']:03}")
    lines.extend(["", "## 同题结果变化", ""])
    for label, ids in changes.items():
        lines.append(f"- {label} {len(ids)} 题　{'、'.join(ids) or '无'}")
    lines.extend(["", "## 运行明细", "",
                  "|轮次|首条命中|前五命中|作答|引用命中|事实全中|拒答|错误|中位秒数|P95 秒数|累计秒数|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for label, rows in runs:
        durations = sorted(r["elapsed_s"] for r in rows)
        keys = ("top1", "top5", "generated", "citation", "all_facts", "abstained", "error")
        counts = "|".join(str(sum(r["score"][k] for r in rows)) for k in keys)
        lines.append(f"|{label}|{counts}|{statistics.median(durations):.2f}|{durations[94]:.2f}|{sum(durations):.2f}|")

    # 中文：核验覆盖是已核验通过加核验拦截占全体的比例，与答案是否正确分开统计。
    # 模型从每条响应取值，未返回名称保留缺失数量，不根据启动参数猜测。
    # English: Coverage counts both accepted and rejected verification decisions.
    # Read model identity from individual responses. Never infer missing model
    # identities or verifier states from configuration or successful answers.
    lines.extend(["", "## 二次核验", "",
                  "覆盖率按核验通过和拦截合计占全部请求的比例计算。没有上报核验字段的轮次无法确认覆盖率。", "",
                  "|轮次|核验通过|核验拦截|未运行|未记录|已知覆盖率|",
                  "|---|---:|---:|---:|---:|---:|"])
    for label, rows in runs:
        v = Counter(row["response"].get("verification") for row in rows)
        known = v["verified"] + v["rejected"]
        rate = "未知" if v[None] == len(rows) else ("至少 " if v[None] else "") + f"{known/len(rows):.1%}"
        lines.append(f"|{label}|{v['verified']}|{v['rejected']}|{v['not_run']}|{v[None]}|{rate}|")
    lines.extend(["", "## 响应中记录的模型及次数", "", "|轮次|生成模型|向量模型|重排模型|", "|---|---|---|---|"])
    for label, rows in runs:
        responses = [row["response"] for row in rows]
        traces = [r.get("retrieval") or {} for r in responses]
        names = [models(r.get("model") for r in responses)]
        names.extend(models(t.get(field) for t in traces) for field in ("embedding_model", "reranker_model"))
        lines.append(f"|{label}|{'|'.join(names)}|")
    lines.extend(["", "## 题库 SHA-256 指纹", ""])
    for label, rows in runs:
        for vendor, digest in rows[0]["hashes"].items():
            lines.append(f"- {label} {vendor}　{digest}")
    return "\n".join(lines) + "\n"


def main():
    # 中文：传入三份可信的外部 run 目录，需读取上级题库及结果文件，并向报告目录写入。
    # 全程离线。成功时打印报告路径，错误时终止并保留原结果。重跑前可用 --output
    # 指定新文件保留旧报告，无需回滚服务或题库。
    # English: Pass three trusted external run directories and allow read access to
    # their parent case files. Only the Markdown output needs write access. Offline
    # checks finish before publication. Use a fresh --output to preserve old reports.
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "paired", "blind"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runs = [p.resolve(strict=True) for p in (args.baseline, args.paired, args.blind)]
    output = (args.output or runs[2].parent / "comparison.md").resolve()
    if len(set(runs)) != 3:
        parser.error("Expected three distinct run directories")
    if output.suffix.lower() != ".md" or output.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Choose an external Markdown output file")
    if output in (run / "summary.md" for run in runs):
        parser.error("Do not overwrite an input summary")
    save(output, render(*(read_run(run) for run in runs)))
    print(output)


if __name__ == "__main__":
    main()
