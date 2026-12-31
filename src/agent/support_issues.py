"""Independent BM25 and multilingual vector retrieval over manual issue entries."""
import argparse
import hashlib
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np

import support_encoders as models
from tools.rank_fusion import rrf_fuse, rrf_scores


_DELL = re.compile(r"(?:MDT|PSSL[A-Z0-9]+|SDNAS)-[0-9]+", re.I)
_EVENT = re.compile(r"[0-9]+[.][0-9]+")
_GROUP = re.compile(r"[0-9]+ +[-–] +.+")
_SECTION = re.compile(r"(?:Table +[0-9]+[.:]? +)?(known issues|resolved issues|issues resolved|fixed issues)\b", re.I)
_END = re.compile(r"Limitations(?: in PowerStoreOS.*)?|Environment and system requirements|Installation considerations|Installation and upgrade considerations|Where to get help|New features|Changed features|Additional resources|Support and other resources|Notes, cautions, and warnings", re.I)
_SEVERITY = {"Info", "Warning", "Error", "Critical", "Resolved", "Informational"}


def _pages(pages):
    for page, text in pages:
        lines = [" ".join(s.split()) for s in text.splitlines() if s.strip()]
        for i, line in enumerate(lines):
            if line == str(page) and (i < 2 or i == len(lines)-1):
                continue
            yield str(page), line


def _msa(pages):
    # Keep pending IDs across page breaks, e.g. an ID printed on the final line
    # followed by its severity and recommended action on the next page.
    group = ""
    entry = None
    lines = []
    pending = None
    for page, line in _pages(pages):
        if line.startswith("Chapter "):
            if entry and not line.lower().endswith("event reference"):
                break
            continue
        if _GROUP.fullmatch(line):
            if entry:
                yield *entry, "\n".join(lines)
            entry, pending, lines, group = None, None, [], line
            continue
        if pending:
            if line in _SEVERITY:
                if entry:
                    yield *entry, "\n".join(lines)
                entry = pending
                lines = [entry[1], line]
                if group and group.split()[0] == entry[1].split(".")[0]:
                    lines.append(group)
                pending = None
                continue
            if entry:
                lines.append(pending[1])
            pending = None
        if _EVENT.fullmatch(line):
            pending = page, line
        elif entry:
            lines.append(line)
    if entry:
        yield *entry, "\n".join(lines)


def _dell(pages):
    # The PDF text export repeats column labels. Ignore those but retain
    # continuations and keep both identifiers if one row has two issue IDs.
    section, entry, lines, prefix = "", [], [], ""
    for page, line in _pages(pages):
        if line.endswith("-") and re.fullmatch(r"(?:MDT|PSSL[A-Z0-9]+|SDNAS)-", line):
            prefix = line
            continue
        if prefix:
            line, prefix = prefix + line, ""
        section_match = _SECTION.match(line)
        if section_match or _END.fullmatch(line):
            status = ("Known Issues" if section_match[1].lower().startswith("known") else "Resolved Issues") if section_match else ""
            if not status or status != section:
                if entry:
                    for pg, code in entry:
                        yield pg, code, "\n".join(lines)
                entry, lines, section = [], [], status
            continue
        if re.fullmatch(r"(?:Dell (?:EMC )?)?PowerStore(?:OS)? Release Notes|Issue ID|Functional(?: Area)?(?: Description)?|Area|Description|Workaround(?:/(?:Resolution|Solution))?", line, re.I):
            continue
        if line.lower().startswith(("the following high severity issues", "the following issues have been resolved", "table ")) and "issue" in line.lower():
            continue
        issue = line.removesuffix(" and").rstrip(",")
        if _DELL.fullmatch(issue):
            if entry and not _DELL.fullmatch(lines[-1].removesuffix(" and").rstrip(",")):
                for pg, code in entry:
                    yield pg, code, "\n".join(lines)
                entry, lines = [], []
            if not entry and section:
                lines.append(section)
            entry.append((page, issue.upper()))
            lines.append(line)
        elif entry:
            lines.append(line)
    if entry:
        for pg, code in entry:
            yield pg, code, "\n".join(lines)


def _index_path(root, schema="e5-issue-v2"):
    stat = (root / "support-pages.sqlite3").stat()
    identity = (stat.st_size, stat.st_mtime_ns, models.EMBED_MODEL, schema)
    key = hashlib.sha256(repr(identity).encode()).hexdigest()
    return root / "support-issues" / (key + ".sqlite3")


def _read(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _entries(source):
    from itertools import groupby

    rows = source.execute(
        "SELECT product,release,file,url,page,body FROM pages WHERE product LIKE 'MSA %' "
        "OR (product='PowerStore' AND release!='' AND file NOT LIKE '%guide-%') "
        "ORDER BY product,release,file,url,CAST(page AS INTEGER)"
    )
    for (product, release, file, url), group in groupby(rows, key=lambda row: row[:4]):
        pages = (row[4:] for row in group)
        parser = _dell if product == "PowerStore" else _msa
        seen = set()
        for page, code, body in parser(pages):
            if (page, code, body) in seen:
                continue
            seen.add((page, code, body))
            yield product, release, file, url, page, code, body


def _semantic(body):
    # Repeated fixes across releases share one vector. Keep full original text
    # for citations but match symptoms before generic remediation boilerplate.
    lines = [line for line in body.splitlines() if not _DELL.fullmatch(line) and not _EVENT.fullmatch(line)]
    return " ".join(lines).split("Recommended action:")[0].strip()[:1050] or body


def _populate(source, dest, previous):
    # 中文：按文档分别切分，源库只读。FTS5 是 SQLite 全文搜索模块，用于关键词排序。
    # English: Parse each document separately from the read-only page database.
    # SQLite FTS5 supplies keyword ranking; metadata scopes results before the limit.
    dest.execute("CREATE VIRTUAL TABLE issues USING fts5(product UNINDEXED, release UNINDEXED, file UNINDEXED, url UNINDEXED, page UNINDEXED, code, body, vector_id UNINDEXED)")
    dest.execute("CREATE TABLE vectors(id INTEGER PRIMARY KEY, embedding BLOB)")
    unique = {}
    count = 0
    for row in _entries(source):
        key = _semantic(row[-1])
        idx = unique.setdefault(key, len(unique))
        dest.execute("INSERT INTO issues VALUES(?,?,?,?,?,?,?,?)", (*row, idx))
        count += 1
    if not count:
        raise ValueError("No release-note issues or MSA events detected")
    print(count, "entries,", len(unique), "distinct passages", flush=True)
    # 中文：按长度分批减少补齐成本。校验维度与有限值后写临时库。日志在当前终端。
    # English: Group similar lengths to reduce padding. Validate each local E5
    # embedding before writing the staged database. Progress appears on stdout.
    # 中文：升级解析器时仅复用同源、同模型、同文本的旧向量。旧版只读，缺失时完整编码。
    # English: When changing parser versions, reuse only the same snapshot, model
    # and exact passage text. The old index is read-only and optional.
    reused = set()
    if previous.exists():
        with closing(_read(previous)) as old:
            for body, blob in old.execute("SELECT body,embedding FROM issues JOIN vectors ON vector_id=id"):
                key = _semantic(body)
                if key in unique and key not in reused and len(blob) == 384 * 4 and np.isfinite(np.frombuffer(blob, dtype="<f4")).all():
                    dest.execute("INSERT INTO vectors VALUES(?,?)", (unique[key], blob))
                    reused.add(key)
        print(len(reused), "reused", flush=True)
    keys = sorted(unique.keys() - reused, key=lambda k: (len(k), k))
    for i in range(0, len(keys), 64):
        group = keys[i:i+64]
        matrix = models.encode(group)
        if matrix.shape != (len(group), 384) or not np.isfinite(matrix).all():
            raise ValueError("Invalid embedding batch")
        dest.executemany("INSERT INTO vectors VALUES(?,?)", [
            (unique[key], vector.astype("<f4").tobytes()) for key, vector in zip(group, matrix)
        ])
        if i % 512 == 0:
            print(i + len(group), "/", len(keys), flush=True)
    dest.commit()


def build(root: Path):
    # 中文：仅需本地模型、页面库读权限和资料目录写权限。已有同版索引可复用。
    # English: Requires local weights, page DB read access and reference directory
    # write access. No network, keys or customer data. Reuse an existing snapshot.
    path = _index_path(root)
    if path.is_file():
        return path
    path.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with closing(_read(root / "support-pages.sqlite3")) as src, closing(sqlite3.connect(staged)) as dest:
            src.execute("BEGIN")
            _populate(src, dest, _index_path(root, "e5-issue-v1"))
        # 中文：源库变化则放弃发布。异常只清理临时目录，修复后可重跑，旧索引不变。
        # English: Abort on source drift. Errors clean only this temporary folder.
        # Existing indexes remain available for rollback. Fix the cause and rerun.
        if path != _index_path(root):
            raise RuntimeError("Page DB changed during indexing")
        os.replace(staged, path)
    return path


@lru_cache(maxsize=72)
def _scope(path, product, scope):
    with closing(_read(path)) as db:
        rows = db.execute(
            "SELECT i.rowid,i.code,v.embedding FROM issues i JOIN vectors v ON i.vector_id=v.id "
            "WHERE i.product=? AND (? IS NULL OR i.release=?) ORDER BY i.rowid",
            (product, scope, scope),
        ).fetchall()
    if not rows:
        return None
    ids, codes, blobs = zip(*rows)
    return ids, dict(zip(ids, codes)), np.frombuffer(b"".join(blobs), dtype="<f4").reshape(len(ids), 384)


def _matches(code, wanted):
    return code == wanted or (wanted.isdecimal() and code.startswith(wanted + "."))


def issue_candidates(root: Path, product: str, scope: str | None, question: str,
                     codes: list[str], words: list[str]):
    """Return up to 12 fused issues, or None when the normal page index should serve."""
    if product == "PowerStore":
        if not scope and not codes:
            return None  # An unscoped search can also match operational guides.
        if any(not _DELL.fullmatch(c) for c in codes):
            return None
    elif not product.startswith("MSA ") or any(not (_EVENT.fullmatch(c) or c.isdecimal()) for c in codes):
        return None
    path = _index_path(root)
    if not path.is_file():
        return None
    current = _scope(path, product, scope)
    if current is None:
        return None
    ids, by_id, matrix = current
    wanted = list(dict.fromkeys(code.upper() for code in codes))
    terms = wanted or words
    query = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms if t.strip())
    if wanted:
        query = "code : (" + query + ")"
    with closing(_read(path)) as db:
        sparse = []
        if query:
            for rid, in db.execute(
                "SELECT rowid FROM issues WHERE issues MATCH ? AND product=? "
                "AND (? IS NULL OR release=?) ORDER BY rank,rowid",
                (query, product, scope, scope),
            ):
                if not wanted or any(_matches(by_id[rid], c) for c in wanted):
                    sparse.append(rid)
                if len(sparse) == 32:
                    break
        similarities = matrix @ models.encode_query(question)
        dense = {ids[i]: float(similarities[i]) for i in np.argsort(-similarities, kind="stable")[:32]}
        ranked = [sparse, list(dense)]
        scores = rrf_scores(ranked)
        fused = rrf_fuse(ranked)
        trace = {"dense": len(dense), "sparse": len(sparse), "fused": len(fused)}
        if wanted:
            # An incident mentioned in a neighbour's action list is not itself
            # that incident. Never relax a requested identifier or mix variants.
            selected = [[rid for rid in fused if _matches(by_id[rid], code)] for code in wanted]
            if not all(selected):
                return [], trace
            fused = list(dict.fromkeys(rid for group in selected for rid in group))
        hits = []
        for rid in fused[:12]:
            file, page, url, release, code, body = db.execute(
                "SELECT file,page,url,release,code,body FROM issues WHERE rowid=?", (rid,)
            ).fetchone()
            hits.append(dict(file=file, page=page, url=url, release=release, issue_id=code,
                             excerpt=body[:1600], context=body, dense_score=dense.get(rid),
                             rrf_score=scores[rid]))
        return hits, trace


if __name__ == "__main__":
    # 中文：传入已建好的手册目录。成功打印新索引路径，失败在终端显示原因并非零退出。
    # English: Supply the prepared manual root. Success prints the published path,
    # failure reports the error in this terminal with a nonzero exit status.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print("Ready:", build(parser.parse_args().root.resolve(strict=True)))
