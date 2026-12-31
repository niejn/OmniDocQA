"""Read-only, offline manual search. Scope is always resolved before ranking."""
import re
import sqlite3
from functools import lru_cache
from pathlib import Path


def _open(root: Path):
    path = (root / "support-pages.sqlite3").resolve(strict=True)
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def catalog(root: Path) -> list[dict]:
    stat = (root / "support-pages.sqlite3").stat()
    return _catalog(root, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=4)
def _catalog(root: Path, modified: int, size: int) -> list[dict]:
    db = _open(root)
    try:
        grouped: dict[str, list[str]] = {}
        for name, version in db.execute("SELECT DISTINCT product, release FROM pages ORDER BY product, release DESC"):
            versions = grouped.setdefault(name, [])
            if version:
                versions.append(version)
        return [{"name": k, "releases": sorted(v, key=_version_key, reverse=True)} for k, v in grouped.items()]
    finally:
        db.close()


KEYWORDS = {
    "创建卷": "create volume", "新建卷": "create volume", "映射": "map volumes host",
    "升级": "upgrade", "磁盘": "disk", "故障": "failure", "告警": "alert",
    "备份": "backup", "快照": "snapshot", "恢复": "restore", "复制": "replication",
    "容量": "capacity", "配置": "configuration", "登录": "login", "网络": "network",
    "采集": "scrape", "抓取": "scrape", "端口回切": "failback", "回切": "failback",
    "创建磁盘组": "disk group creation", "主机": "host", "存储池": "pool",
}


def _version_key(value: str):
    return [int(n) if n.isdigit() else -1 for n in re.split(r"(\d+)", value)]


@lru_cache(maxsize=4)
def _headings(root: Path, modified: int, size: int):
    # One scan per published index, not a full scan for each result card.
    db = _open(root)
    try:
        return dict(db.execute(
            "SELECT file, substr(body,1,240) FROM pages WHERE page='1' AND file LIKE '%guide-%'"
        ))
    finally:
        db.close()


def _query(product: str, release: str | None, question: str):
    """Separate named document versions from issue identifiers and event numbers."""
    version = re.compile(
        r"(?:(?:版本|固件|version|PowerStore(?:OS)?|Prometheus|ONTAP|v)\s*[:：]?\s*"
        r"(\d+(?:\.\d+)*\.(?:\d+|x))|(?<![A-Za-z0-9.])(\d+(?:\.\d+){2,}|\d+\.x)(?![.\d]))", re.I
    )
    requested = {v.lower() for pair in version.findall(question) for v in pair if v}
    if len(requested) > 1 or (release and requested and release.lower() not in requested):
        return None, None, []
    scope = release or next(iter(requested), None)
    remaining = version.sub(" ", question)
    codes = re.findall(
        r"(?<![A-Za-z0-9.])(?:[A-Za-z][A-Za-z0-9]+-\d+|0x[0-9a-f]+|\d+(?:\.\d+)+)(?![A-Za-z0-9.])",
        remaining, re.I,
    )
    codes += re.findall(r"(?:事件(?:编号|号)?|event(?: id)?)\s*[:：#]?\s*(\d+)(?![\d.])", remaining, re.I)
    if codes:
        return scope, list(dict.fromkeys(codes)), []
    phrases = {
        "创建卷组": "create volume group", "创建卷": "create volumes",
        "新建卷": "create volumes", "创建磁盘组": "disk group creation",
        "精简配置": "thin provisioning", "精简置备": "thin provisioning",
        "精简分配": "thin provisioning", "端口回切": "failback", "回收站": "recycle bin",
        "保护策略": "protection policy", "快照规则": "snapshot rule",
        "创建快照": "create snapshot", "挂载卷": "map volumes host",
        "扩容": "increase size", "主机组": "host group", "创建文件系统": "create file system",
        "删除卷": "delete volume", "文件系统": "file system", "链路聚合": "link aggregation",
        "抓取间隔": "scrape_interval", "采集间隔": "scrape_interval",
        "远程写入": "remote_write", "服务发现": "service discovery",
        "保留时间": "retention", "保留期": "retention", "存储池": "storage pool",
        "磁盘组": "disk group", "故障转移": "failover", "告警规则": "alerting rules",
        "性能指标": "performance metrics", "数据压缩": "compression", "重复数据删除": "deduplication",
        "创建": "create", "卷": "volume", "文件共享": "file share", "证书": "certificate",
        "用户": "user", "加密": "encryption", "时区": "time zone", "集群": "cluster",
        **KEYWORDS,
    }
    ignored = set("a an the what how is are can should would to of and on or with in for does when "
                  "i my do this its use using please why show me hpe dell os powerstoreos".split())
    ignored.update(product.lower().split())
    tokens = [t for t in re.findall(r"[a-z][a-z0-9_-]+", remaining.lower()) if t not in ignored]
    exact = [t for t in tokens if "_" in t]
    if exact:
        return scope, exact, []
    phrases.update({"上传":"upload","失败":"failure","连接":"connect","超时":"timeout","无法":"cannot","控制器":"controller","浏览器":"browser","错误":"error","缓存":"cache","日志":"log","名称":"name","长度":"length"})
    for phrase in sorted(phrases, key=len, reverse=True):
        if phrase in remaining:
            remaining = remaining.replace(phrase, " ")
            tokens.extend(phrases[phrase].split())
    return scope, [], list(dict.fromkeys(tokens))[:10]


def _window(body: str, needle: str, limit: int) -> str:
    """Keep nearby warnings and column labels, even when FTS snippets omit them."""
    index = max(0, body.casefold().find(needle.casefold()))
    start = max(0, min(index - limit // 4, len(body) - limit))
    return body[start:start+limit].strip()


def _title(product, release, file, first):
    name = Path(file).stem
    if "guide-" in name:
        heading = re.split(r"Version |5\.x|\b20\d\d\b|Abstract|After completing", first)[0]
        heading = re.sub(r"^.*?PowerStore\s*", "", heading, flags=re.S)
        name = " ".join(heading.split())[:98] or name
    elif product == "PowerStore" and release:
        name = "Release Notes"
    elif product == "MSA 2070/2072":
        name = "Event Descriptions Reference Guide"
    elif product == "Alletra 9000":
        name = "HPE Advisory · Port Failback"
    return f"{product} {release}".rstrip() + " · " + name


class Results(list):
    """List-compatible result for the API and older offline callers."""

    def __init__(self):
        super().__init__()
        self.trace = dict(engine="none", dense=0, sparse=0, fused=0, reranked=0,
                          embedding_model="", reranker_model="", query="")


def _passage(product, body, codes, patterns, offset, marker, words):
    """Keep issue boundaries. A row on the same PDF page is not a citation."""
    if patterns:
        positions = []
        for pattern in patterns:
            matches = list(pattern.finditer(body))
            # Prefer the event heading over a reference in another event's prose.
            heading = next((m for m in matches if not body[:m.start()].split("\n")[-1].strip()), None)
            positions.append((heading or matches[0]).start())
        positions.sort()
        start, last = positions[0], positions[-1]
        if re.match(r"[A-Za-z]+-\d+", codes[0]):
            boundary = re.search(r"\n\s*[A-Z]{2,10}-\d+\b", body[last+1:])
            stop = last+1+boundary.start() if boundary else len(body)
            header = re.search(r"Resolved Issues|Known Issues|Fixed Issues", body[:190], re.I)
            return ((header[0]+"\n" if header else "") + body[start:stop][:2800]).strip()
        if product.startswith("MSA"):
            boundary = re.search(r"\n\s*(?:\d+\s+-\s+|\d+\.\d+\s*\n)", body[last+1:])
            stop = last+1+boundary.start() if boundary else len(body)
            return body[start:min(stop, start+2800)].strip()
    if not patterns:
        # A release-note table can list many unrelated problems on one page.
        # Prefer the row covering the most query terms, then the nearest vector.
        row_pattern = (r"(?m)^[ \t]*\d+\.\d+\s*\n(?=Warning|Info|Critical|Error)"
                       if product.startswith("MSA") else r"(?m)^[ \t]*[A-Z]{2,10}-\d+\b")
        starts = [m.start() for m in re.finditer(row_pattern, body)]
        if starts:
            rows = [(a, body[a:b].strip()) for a, b in zip(starts, starts[1:] + [len(body)])]
            terms = set(words)
            def affinity(row):
                pos, text = row
                overlap = terms.intersection(re.findall(r"[a-z][a-z0-9_-]+", text.lower()))
                common = max(0, min(offset+640, pos+len(text)) - max(pos, offset))
                return len(overlap), common, -abs(offset-pos)
            row = max(rows, key=affinity)
            if affinity(row)[0] >= min(2, len(terms)):
                header = re.search(r"Resolved Issues|Known Issues|Fixed Issues", body[:190], re.I)
                return ((header[0]+"\n" if header else "") + row[1][:2800]).strip()
    if not marker:
        marker = body[offset:offset+50]
    return _window(body, marker, 2400)


def retrieve(root: Path, product: str, release: str | None, question: str, *, expand=False) -> list[dict]:
    from support_sources import source_url
    from support_vectors import nearest
    from tools.rank_fusion import rrf_fuse, rrf_scores

    out = Results()
    trace = out.trace
    scope, codes, words = _query(product, release, question)
    if codes is None or not product.strip() or not question.strip():
        return out
    english = None
    if expand and not codes and re.search(r"[一-鿿]", question):
        from support_llm import symptom_query
        english = symptom_query(question)
        if english:
            # Translated terms can expand lexical search, never modify product,
            # version, identifiers or the original multilingual vector query.
            stop = {"the", "and", "for", "from", "when", "with", "after", "how", "are", "what", "why"}
            translated = [t for t in re.findall(r"[a-z]{3,}", english.lower()) if t not in stop]
            words = list(dict.fromkeys(words + translated))[:20]
    terms = codes or words
    if len(terms) > 24:
        return out
    patterns = [
        re.compile(r"(?<![A-Za-z0-9_.-])"+re.escape(code)+r"(?![A-Za-z0-9_]|[.-]\w)", re.I)
        for code in codes
    ]
    # Code tokens are mandatory. For natural language independent BM25 and dense
    # retrieval may find different pages. Never translate or relax a code match.
    joiner = " AND " if codes else " OR "
    match = joiner.join(f'"{term}"' for term in terms)
    additional = []
    if codes:
        additional = re.findall(r"[A-Za-z][A-Za-z_]{2,}", question)
    query = english or " ".join(dict.fromkeys(terms + additional))[:400] or question[:400]
    trace["query"] = query
    from support_issues import issue_candidates
    matched = issue_candidates(root, product, scope, question, codes, words)
    if matched is not None:
        from support_encoders import EMBED_MODEL, RERANK_MODEL, rerank
        candidates, counts = matched
        trace.update(counts)
        trace.update(unit="issue", engine="hybrid", embedding_model=EMBED_MODEL)
        if not candidates:
            return out
        # Match the original symptom and each complete incident in their own
        # languages. Never append unrelated entries from the same page.
        values = rerank(question, [item["excerpt"] for item in candidates])
        if len(values) != len(candidates):
            raise ValueError("Incomplete issue reranking")
        for item, score in zip(candidates, values):
            item.update(title=_title(product, item["release"], item["file"], ""),
                        page=str(item["page"]), rerank_score=float(score),
                        source_url=source_url(item["file"], str(item["page"])))
        trace.update(reranked=len(values), reranker_model=RERANK_MODEL)
        candidates.sort(key=lambda item: (-item["rerank_score"], -item["rrf_score"]))
        out.extend(candidates[:5])
        return out
    trace["unit"] = "page"
    db = _open(root)
    try:
        db.execute("BEGIN")
        scopes = [(product, scope)] if scope else [
            (product, row[0]) for row in db.execute(
                "SELECT DISTINCT release FROM pages WHERE product=?", (product,)
            )
        ]
        sparse = {}
        for rid, snippet, body in db.execute(
            "SELECT rowid,snippet(pages,0,'','','…',45),body FROM pages "
            "WHERE pages MATCH ? AND product=? AND (? IS NULL OR release=?) ORDER BY rank",
            (match, product, scope, scope),
        ) if match else ():
            if all(p.search(body) for p in patterns):
                sparse[rid] = snippet.strip("…").strip()[:42]
            if len(sparse) == 32:
                break
        trace.update(engine="bm25", sparse=len(sparse))
        dense = {}
        try:
            from support_encoders import EMBED_MODEL, RERANK_MODEL, rerank
            dense = nearest(root, scopes, question)
            trace.update(embedding_model=EMBED_MODEL, dense=len(dense), engine="hybrid")
        except (FileNotFoundError, ImportError):
            # A clean checkout or an unpublished partition can still serve
            # keyword-only references. The API reports the actual engine.
            rerank = None
        ranked = [list(sparse), list(dense)]
        scores = rrf_scores(ranked)
        fused = rrf_fuse(ranked)
        trace["fused"] = len(fused)
        candidates = []
        for rid in fused:
            row = db.execute(
                "SELECT file,page,url,release,body FROM pages WHERE rowid=? AND product=? "
                "AND (? IS NULL OR release=?)", (rid, product, scope, scope)
            ).fetchone()
            if not row:
                continue
            file, page, url, ver, body = row
            if any(not p.search(body) for p in patterns):
                continue
            score, offset = dense.get(rid, (None, 0))
            if not codes and rid not in sparse and (score is None or score < 0.70):
                continue
            marker = sparse.get(rid, "")
            if not marker and score is not None:
                marker = body[offset:offset+50]
            context = _passage(product, body, codes, patterns, offset, marker, words)
            excerpt = _window(context, codes[0] if codes else marker, 1200)
            first = ""
            if "guide-" in file:
                stat = (root / "support-pages.sqlite3").stat()
                first = _headings(root, stat.st_mtime_ns, stat.st_size).get(file, "")
            candidates.append(dict(
                title=_title(product, ver, file, first), page=str(page), file=file, url=url,
                release=ver, excerpt=excerpt, context=context, source_url=source_url(file,str(page)),
                dense_score=score, rrf_score=scores[rid], rerank_score=None,
            ))
            if len(candidates) >= 16:
                break
        if candidates and rerank is not None:
            try:
                values = rerank(question, [item["excerpt"] for item in candidates])
            except FileNotFoundError:
                # A missing reranker does not invalidate already fused results.
                out.extend(candidates[:5])
                return out
            if len(values) != len(candidates):
                raise ValueError("Incomplete reranker results")
            for item, value in zip(candidates, values):
                item["rerank_score"] = float(value)
            trace.update(reranked=len(values), reranker_model=RERANK_MODEL)
            candidates.sort(key=lambda item: (-item["rerank_score"], -item["rrf_score"]))
        out.extend(candidates[:5])
        return out
    finally:
        db.close()
