"""Append-only call records; metadata can be atomically updated."""

import json
import math
from pathlib import Path
import threading

LOCK = threading.RLock()
ROOT = Path(__file__).resolve().parents[2]


def append_jsonl(path, row):
    with LOCK:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def done_keys(path, fields):
    return {tuple(row.get(k, "primary") if k == "attempt" else row[k] for k in fields) for row in read_jsonl(path)
            if row.get("error") is None and row.get("parsed") is not None}


def write_meta(path, value):
    with LOCK:
        temporary = Path(path).with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)


def cost(row, prices):
    price = prices.get(row.get("returned_model")) or prices.get(row["model"], {})
    tokens = [row.get("input_tokens"), row.get("output_tokens")]
    rates = [price.get("input_per_mtok"), price.get("output_per_mtok")]
    if any(x is None for x in tokens + rates):
        return None
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in tokens + rates):
        raise ValueError("Tokens and prices must be nonnegative numbers")
    return sum(t * p for t, p in zip(tokens, rates)) / 1_000_000
