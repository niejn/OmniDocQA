"""Version-partitioned local vector index for the published SQLite manual pages."""
import argparse
import hashlib
import os
import sqlite3
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

# Each passage has its own embedding. Keep overlapping context across boundaries
# and map every vector back to an exact original page and character position.
WIDTH = 640
STRIDE = 520


def partitions(db, product=None, release=None):
    sql = "SELECT DISTINCT product,release FROM pages"
    params = []
    if product:
        sql += " WHERE product=?"
        params.append(product)
        if release:
            sql += " AND release=?"
            params.append(release)
    return list(db.execute(sql, params))


def index_path(root, product, release, model):
    stat = (root / "support-pages.sqlite3").stat()
    key = repr((stat.st_size, stat.st_mtime_ns, product, release, model, WIDTH, STRIDE, "e5-passage-v1"))
    return root / "support-vectors" / (hashlib.sha256(key.encode()).hexdigest() + ".npz")


def build_partition(db, root, product, release):
    from support_encoders import EMBED_MODEL, encode

    path = index_path(root, product, release, EMBED_MODEL)
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    row_ids, starts, texts, groups = [], [], [], []
    query = "SELECT rowid,body FROM pages WHERE product=? AND release=? ORDER BY rowid"
    for rowid, body in db.execute(query, (product, release)):
        for offset in range(0, len(body), STRIDE):
            passage = body[offset:offset + WIDTH].strip()
            if passage:
                row_ids.append(rowid)
                starts.append(offset)
                texts.append(passage)
                if len(texts) == 64:
                    groups.append(encode(texts))
                    texts.clear()
            if offset + WIDTH >= len(body):
                break
    if texts:
        groups.append(encode(texts))
    vectors = np.concatenate(groups) if groups else np.empty((0, 384), np.float32)
    if len(vectors) != len(row_ids) or not np.isfinite(vectors).all():
        raise ValueError("Encoder returned malformed vectors")

    # 中文：所有向量成功后才在相同目录原子发布，失败只清理本次临时文件。
    # English: Publish only a complete partition. Failure leaves older indexes
    # untouched and removes only the temporary file created by this run.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as stream:
            np.savez(stream, rows=np.asarray(row_ids, dtype=np.int64),
                     starts=np.asarray(starts, dtype=np.int32), vectors=vectors)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    print(product, release or "(unversioned)", len(row_ids), flush=True)


@lru_cache(maxsize=72)
def _read(path):
    with np.load(path, allow_pickle=False) as data:
        return data["rows"], data["starts"], data["vectors"]


def nearest(root, scopes, query, limit=32):
    """Independent cosine search. Neither FTS hits nor their order are inputs."""
    from support_encoders import EMBED_MODEL, encode_query

    paths = [index_path(root, p, v, EMBED_MODEL) for p, v in scopes]
    if not paths or not all(p.is_file() for p in paths):
        raise FileNotFoundError("Missing or stale vector partition")
    vector = encode_query(query)
    best = {}
    for path in paths:
        rows, starts, matrix = _read(path)
        scores = matrix @ vector
        for i in np.argsort(-scores, kind="stable"):
            key = int(rows[i])
            score = float(scores[i])
            if key not in best or best[key][0] < score:
                best[key] = (score, int(starts[i]))
            if len(best) >= limit and score < threshold(best, limit):
                break
    return dict(sorted(best.items(), key=lambda item: -item[1][0])[:limit])


def threshold(scores, limit):
    return sorted((pair[0] for pair in scores.values()), reverse=True)[limit-1]


def main():
    # 中文：输入已核准的本地手册库，需要只读 SQLite 和向量目录写权限。模型须先下载。
    # English: Require a trusted local manual index, read access to SQLite, write
    # access to support-vectors and installed weights. No network or secrets.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--product", action="append", help="Repeat to limit products")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    db = sqlite3.connect((root / "support-pages.sqlite3").as_uri()+"?mode=ro", uri=True)
    try:
        # 中文：保持同一数据库快照。终端逐分区打印数量，报错后修复再运行可续建。
        # English: Hold a consistent snapshot. Progress and errors go to the console.
        # Rerun after failure to resume. Rebuilding the page DB invalidates old files.
        db.execute("BEGIN")
        scopes = partitions(db)
        if args.product:
            scopes = [s for s in scopes if s[0] in args.product]
        if not scopes:
            parser.error("No matching products")
        for product, release in sorted(scopes, key=lambda pair: (
            pair[0] == "ONTAP", pair[1] == "5.x", pair[0], pair[1]
        )):
            build_partition(db, root, product, release)
        print("Ready:", len(scopes), "partitions")
    finally:
        db.close()


if __name__ == "__main__":
    main()
