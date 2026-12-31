"""Conservative release-note facts. No inference from a matching page alone."""
import re

_ID = re.compile(r"(?<![A-Za-z0-9_-])(?:MDT|PSSL[A-Z0-9]+|SDNAS)-[0-9]+(?![A-Za-z0-9_-])", re.I)
_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)+")
_STATUS = re.compile(
    r"(?:请问|请确认|请核对|请帮我查一下)?(?:在|关于)?(?:这个|该)?(?:问题|故障|缺陷|问题编号)?"
    r"(?:在|中|里|的|这个版本|该版本|版本|发行说明|发布说明|是否|是不是|有没有|已经|已|被|列为|列入|属于|得到|算|是|为)*"
    r"(?:解决|修复)(?:的问题|问题|了)?(?:吗|么|没有)?"
    r"|(?:is|was|has|had)?\s*(?:the\s+)?(?:issue\s+|bug\s+)?(?:been\s+)?(?:already\s+)?"
    r"(?:fixed|resolved)(?:\s+issues?)?(?:\s+in)?", re.I
)


def _status_request(question: str) -> tuple[str, str | None] | None:
    # Match a complete status question. A blacklist of troubleshooting verbs
    # would still accept requests for explanations or unrelated follow-ups.
    question = re.sub(r"^#{1,6}\s+", "", question.strip())
    ids = _ID.findall(question)
    if len(ids) != 1:
        return None
    rest = _ID.sub(" ", question)
    versions = _VERSION.findall(rest)
    if len(versions) > 1:
        return None
    rest = re.sub(r"(?:dell\s+)?powerstore(?:os)?", " ", rest, flags=re.I)
    rest = _VERSION.sub(" ", rest).strip(" \t.?？。,:：，")
    rest = re.sub(r"\s+", "" if re.search(r"[\u4e00-\u9fff]", rest) else " ", rest)
    if rest in {"解决", "修复"} or not _STATUS.fullmatch(rest):
        return None
    return ids[0].upper(), versions[0] if versions else None


def exact_fact(question: str, hits: list[dict], release: str | None) -> str | None:
    """Use only scoped issue entries. Preserve original evidence indices."""
    request = _status_request(question)
    if not request:
        return None
    code, named_version = request
    if named_version and release and named_version != release:
        return None
    scope = named_version or release
    facts = {}
    for index, hit in enumerate(hits, 1):
        if str(hit.get("issue_id", "")).upper() != code:
            continue
        version = hit.get("release")
        if not isinstance(version, str) or not _VERSION.fullmatch(version):
            return None
        if scope and scope != version:
            return None
        title = hit.get("title")
        page = str(hit.get("page", ""))
        if title != f"PowerStore {version} · Release Notes" or not re.fullmatch(r"[1-9]\d*", page):
            return None
        if not hit.get("file") or not (hit.get("url") or hit.get("source_url")):
            return None
        # The issue parser places the normalized table heading before the ID.
        # Ignore incidental mentions of the code or of a fix in a workaround.
        lines = [s.strip() for s in (hit.get("excerpt") or "").splitlines() if s.strip()]
        if len(lines) < 3 or lines[1].upper() != code:
            return None
        section = lines[0].lower()
        if section not in {"resolved issues", "known issues"}:
            return None
        if any(s.lower() in {"resolved issues", "known issues"} or _ID.fullmatch(s.removesuffix(" and").rstrip(",")) for s in lines[2:]):
            return None
        if version in facts and facts[version][0] != section:
            return None
        facts.setdefault(version, (section, title, page, index))
    if not facts:
        return None
    results = []
    for section, title, page, index in facts.values():
        label = "已解决问题（Resolved Issues）" if section == "resolved issues" else "已知问题（Known Issues）"
        results.append(f"《{title}》第 {page} 页将 {code} 列在{label}中 [{index}]。")
    return "\n".join(results)
