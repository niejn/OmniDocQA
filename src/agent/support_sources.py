"""Open only verified, published documents. No client-supplied filesystem paths."""
import hashlib
import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(prefix="/agent/api/support")
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "reference" / "OmniDocQA"


def source_id(file: str) -> str:
    return hashlib.sha256(file.encode()).hexdigest()


def source_url(file: str, page: str) -> str:
    suffix = f"#page={int(page)}" if page.isdecimal() and file.lower().endswith(".pdf") else ""
    return f"/agent/api/support/sources/{source_id(file)}{suffix}"


@lru_cache(maxsize=4)
def _documents(manifest: Path, mtime_ns: int):
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    return {source_id(row["file"]): row for row in rows}


@lru_cache(maxsize=128)
def _digest(path: Path, modified: int, size: int) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@router.get("/sources/{identifier}")
def original(identifier: str):
    root = Path(os.environ.get("SUPPORT_REFERENCE_DIR") or DEFAULT_ROOT).resolve()
    try:
        manifest = root / "manifest.json"
        row = _documents(manifest, manifest.stat().st_mtime_ns).get(identifier)
        if not row:
            raise HTTPException(404, "该资料不可用。")
        # The manifest and the active page index must both authorize this file.
        db = sqlite3.connect((root / "support-pages.sqlite3").as_uri() + "?mode=ro", uri=True)
        try:
            if not db.execute("SELECT 1 FROM pages WHERE file=? LIMIT 1", (row["file"],)).fetchone():
                raise HTTPException(404, "资料已下线。")
        finally:
            db.close()
        pdf = row["file"].lower().endswith(".pdf")
        # HTML may contain active third-party code. Serve its verified text export.
        path = (root / (row["file"] if pdf else row["file"] + ".txt")).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "本地原文不存在。")
        stat = path.stat()
        if _digest(path, stat.st_mtime_ns, stat.st_size) != row["sha256" if pdf else "text_sha256"]:
            raise HTTPException(409, "原文已更改，请重新核验资料后再打开。")
        return FileResponse(
            path, media_type="application/pdf" if pdf else "text/plain; charset=utf-8",
            headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
                     "Content-Disposition": "inline", "Referrer-Policy": "no-referrer"},
        )
    except (OSError, KeyError, ValueError, sqlite3.Error) as exc:
        raise HTTPException(503, "本地资料或索引不可用。") from exc

