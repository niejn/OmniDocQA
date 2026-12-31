"""Offline support reference lookup. No network, model, or production database.

Build from a trusted local manifest.json with --build, then search by product.
A release label describes the document, not whether a particular issue applies.
"""
import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path


def build(db: sqlite3.Connection, root: Path) -> None:
    """Replace the local page index atomically after checking each text export."""
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DROP TABLE IF EXISTS pages")
        db.execute(
            "CREATE VIRTUAL TABLE pages USING fts5("
            "body, product UNINDEXED, release UNINDEXED, file UNINDEXED, "
            "page UNINDEXED, url UNINDEXED)"
        )
        for row in rows:
            source = (root / row["file"]).resolve()
            export = Path(str(source) + ".txt").resolve()
            for path, key in [(source, "sha256"), (export, "text_sha256")]:
                if not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f"Invalid path: {path}")
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != row[key]:
                        raise ValueError(f"Checksum mismatch: {path}")
            text = export.read_text(encoding="utf-8")
            parts = re.split(r"(?m)^\[Page (\d+)\]\s*$", text)
            pages = list(zip(parts[1::2], parts[2::2])) if len(parts) > 1 else [("", text)]
            if len(pages) != row["pages"]:
                raise ValueError(f"Page count mismatch: {source}")
            db.executemany(
                "INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?)",
                ((body, row["product"], row["release"], row["file"], page, row["url"])
                 for page, body in pages),
            )


def search(db: sqlite3.Connection, product: str, release: str | None, query: str, limit: int):
    """Require every search term. Never expand a missing release to all releases."""
    terms = re.findall(r"\w+(?:[.-]\w+)*", query)
    if not terms or not product.strip() or not 1 <= limit <= 50:
        raise ValueError("Supply a product, search terms and a limit between 1 and 50")
    match = " AND ".join(f'"{term}"' for term in terms)
    # FTS5 splits punctuation. Recheck identifiers against the original page so
    # an event such as 6.3 cannot silently match 6-3, 6 3 or 6.3.1.
    identifiers = [
        re.compile(r"(?<!\w)(?<!\w[.-])" + re.escape(term) + r"(?!\w|[.-]\w)", re.I)
        for term in terms if any(c.isdigit() for c in term) and ("." in term or "-" in term)
    ]
    cursor = db.execute(
        "SELECT product, release, file, page, url, snippet(pages,0,'[',']','...',28), body "
        "FROM pages WHERE pages MATCH ? AND product = ? COLLATE NOCASE "
        "AND (? IS NULL OR release = ?) ORDER BY rank",
        (match, product, release, release),
    )
    hits = []
    for row in cursor:
        if all(pattern.search(row[-1]) for pattern in identifiers):
            hits.append(row[:-1])
            if len(hits) == limit:
                break
    cursor.close()
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--product")
    parser.add_argument("--release")
    parser.add_argument("--query")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    path = root / "support-pages.sqlite3"
    if not args.build and not (args.product and args.query):
        parser.error("Use --build or supply --product and --query")
    if not args.build and not path.is_file():
        parser.error("Run --build first")
    db = sqlite3.connect(path)
    try:
        if args.build:
            build(db, root)
            print("Indexed pages:", db.execute("SELECT count(*) FROM pages").fetchone()[0])
        if args.product and args.query:
            hits = search(db, args.product, args.release, args.query, args.limit)
            for product, release, file, page, url, excerpt in hits:
                location = f"page {page}" if page else Path(file).suffix[1:].upper()
                print(f"{product} | {release or 'unspecified'} | {file} | {location}")
                print(url, " ".join(excerpt.split()), sep="\n")
            if not hits:
                print("No matching evidence in the selected document scope.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
