"""Offline CPU retrieval models. Only the explicit --download command accesses HF."""
import argparse
import hashlib
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

EMBED_MODEL = "Xenova/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
_ROOT = Path(__file__).resolve().parents[3] / "reference" / "OmniDocQA-models" / "encoders"
_LOAD = threading.Lock()
_ONNX = "onnx/model_quantized.onnx"
_RERANK_ONNX = "onnx/model_qint8_avx512_vnni.onnx"
_TOKENIZER = "tokenizer.json"
_MODELS = {
    EMBED_MODEL: (
        "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
        {
            _ONNX: "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
            _TOKENIZER: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
        },
    ),
    RERANK_MODEL: (
        "1427fd652930e4ba29e8149678df786c240d8825",
        {
            _RERANK_ONNX: "1825907d6c1a9001ff78124780bbde20a614a8c3df3b63409cf3c72c6fe5c8b4",
            _TOKENIZER: "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
        },
    ),
}


def _root() -> Path:
    return Path(os.environ.get("SUPPORT_ENCODER_DIR") or _ROOT).resolve()


def _checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Model checksum mismatch: {path.name}")
    return data


@lru_cache(maxsize=2)
def _load(model: str, root: Path):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    folder = root / model.split("/")[-1]
    _, hashes = _MODELS[model]
    tokenizer = Tokenizer.from_buffer(_checked(folder / _TOKENIZER, hashes[_TOKENIZER]))
    tokenizer.enable_truncation(max_length=512)
    # Both pinned tokenizers use XLM-R's <pad> (ID 1).
    pad = "<pad>"
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad), pad_token=pad)
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, min(int(os.getenv("SUPPORT_ENCODER_THREADS", "2")), 8))
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    weights = _ONNX if model == EMBED_MODEL else _RERANK_ONNX
    session = ort.InferenceSession(
        _checked(folder / weights, hashes[weights]), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def _batches(model: str, items: list):
    # Configure each tokenizer once. Sessions and immutable tokenizer settings can
    # be shared across request threads without serializing independent inference.
    with _LOAD:
        tokenizer, session = _load(model, _root())
    fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
    size = 16 if model == EMBED_MODEL else 4
    for offset in range(0, len(items), size):
        tokens = tokenizer.encode_batch(items[offset:offset + size])
        feed = {
            item.name: np.asarray([getattr(t, fields[item.name]) for t in tokens], dtype=np.int64)
            for item in session.get_inputs()
        }
        output = session.run(None, feed)[0]
        if not np.isfinite(output).all():
            raise ValueError(f"Non-finite inference output from {model}")
        yield output, feed["attention_mask"]


def _embed(texts: list[str]) -> np.ndarray:
    """Return float32 unit vectors in input order (multilingual E5, 384 dimensions)."""
    if not texts:
        return np.empty((0, 384), dtype=np.float32)
    vectors = []
    for hidden, mask in _batches(EMBED_MODEL, texts):
        # Normalizing the masked sum is equivalent to normalizing the masked mean.
        pooled = (hidden * mask[..., None].astype(np.float32)).sum(axis=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("E5 returned a zero vector")
        vectors.append(pooled / norms)
    return np.concatenate(vectors, axis=0)


def encode(texts: list[str]) -> np.ndarray:
    """Index passages using E5's retrieval prefix, independent of text language."""
    return _embed(["passage: " + text for text in texts])


def encode_query(text: str) -> np.ndarray:
    """Encode a search query in the same space, returning one 384-element vector."""
    return _embed(["query: " + text])[0]


def rerank(query: str, texts: list[str]) -> list[float]:
    """Match local_reranker._predict_scores: sigmoid per pair, no implicit sorting."""
    scores = []
    pairs = [(query, text) for text in texts]
    if pairs:
        for logits, _ in _batches(RERANK_MODEL, pairs):
            # Multilingual mMARCO produces a single relevance logit per pair.
            values = np.clip(logits.squeeze(axis=1), -80, 80)
            scores.extend((1.0 / (1.0 + np.exp(-values))).tolist())
    return scores


def _download() -> None:
    # 仅命令行显式请求下载。需要网络和模型目录写权限，不读取业务资料。
    # Only the CLI opt-in uses the network and write access to the model directory.
    # It never reads questions or business data. Paths and outcomes go to stdout.
    import tempfile
    from urllib.request import urlopen

    for name, (revision, assets) in _MODELS.items():
        for relative, digest in assets.items():
            target = _root() / name.split("/")[-1] / relative
            if target.exists():
                # 已有文件只校验。若校验失败，停止并保留原件供人工检查。
                # Verify existing assets first. A mismatch stops the command and
                # preserves the original. Move the bad copy aside before retrying.
                _checked(target, digest)
                print("Verified", target)
                continue
            # 下载到同目录临时文件，校验 SHA-256 后才发布。异常自动清理临时文件。
            # Stage in the same directory. SHA-256 verifies exact pinned bytes
            # before publication. Failures remove only the temporary download.
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{name}/resolve/{revision}/{relative}"
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                candidate = Path(temp) / target.name
                # E5 和 mMARCO 权重各约 118 MB，分块写盘，不把整个网络响应留在内存中。
                # Each model is about 118 MB. Stream bounded blocks to disk. Reject oversized
                # responses before digest verification and discard the staged copy.
                limit = 128 * 1024 * 1024
                with urlopen(url, timeout=90) as response, candidate.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        if output.tell() + len(chunk) > limit:
                            raise ValueError(f"Model asset exceeds size limit: {relative}")
                        output.write(chunk)
                _checked(candidate, digest)
                candidate.replace(target)
            print("Installed", target)


if __name__ == "__main__":
    # 缺少显式参数时仅显示用法，不启动网络请求。
    # A missing opt-in prints usage and starts no network requests.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", required=True)
    parser.parse_args()
    _download()
