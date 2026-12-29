#!/usr/bin/env python3
"""Hold the Q6_K row IDs fixed while replacing the Q4_K output weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from head_sensitivity import _sha256_file, _write_atomic

ROWS = 131072
ROW_BYTES = 1728


def bind(original: Path, replacement: Path, selection: Path, destination: Path) -> dict:
    """Produce a control, without attributing the original calibration to a new head."""
    order_bytes = (original / "order.u32").read_bytes()
    order = json.loads((original / "order.json").read_bytes())
    prefix = order["prefix"]
    if (order["schema"] != "dory2-head-order" or order["version"] != 1
            or type(prefix) is not int or not 4 <= prefix <= ROWS - 4 or prefix % 4
            or len(order_bytes) != ROWS * 4
            or hashlib.sha256(order_bytes).hexdigest() != order["sha256"]):
        raise ValueError("invalid source order")
    ids = np.frombuffer(order_bytes, dtype="<u4")
    if (np.any(ids >= ROWS) or len(np.unique(ids)) != ROWS
            or np.any(ids[1:prefix] <= ids[:prefix - 1])
            or np.any(ids[prefix + 1:] <= ids[prefix:-1])):
        raise ValueError("expected two sorted segments of a vocabulary permutation")
    body = selection.read_bytes()
    layout = json.loads(body)["layout"]
    head = json.loads((replacement / "output.json").read_bytes())
    tensor = head["tensor"]
    if (order["selection_sha256"] != hashlib.sha256(body).hexdigest()
            or order["base_sha256"] != layout["base"]
            or head["native_q6_gguf"]["sha256"] != layout["base"]
            or head["source_gguf"]["sha256"] != layout["model"]):
        raise ValueError("body or checkpoint changed")
    payload = replacement / "output.q4k"
    if (head["schema"] != "dory2-output-head-q4k" or head["version"] != 1
            or tensor["name"] != "output.weight" or tensor["type"] != "Q4_K"
            or tensor["shape"] != [ROWS, 3072] or tensor["row_bytes"] != ROW_BYTES
            or tensor["bytes"] != ROWS * ROW_BYTES or payload.stat().st_size != ROWS * ROW_BYTES
            or _sha256_file(payload) != tensor["sha256"]):
        raise ValueError("invalid replacement Q4_K head")
    if order["q4_sha256"] == tensor["sha256"]:
        raise ValueError("Q4_K payload is unchanged")
    result = {**order, "q4_sha256": tensor["sha256"]}
    destination.mkdir(parents=True, exist_ok=False)
    _write_atomic(destination / "order.u32", order_bytes)
    _write_atomic(destination / "order.json", (json.dumps(result, separators=(",", ":")) + "\n").encode())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True, help="original order directory")
    parser.add_argument("--replacement", type=Path, required=True, help="new Q4_K head directory")
    parser.add_argument("--selection", type=Path, required=True, help="frozen Six selection.json")
    parser.add_argument("--destination", type=Path, required=True, help="new order directory")
    args = parser.parse_args()
    print(json.dumps(bind(**vars(args))))
