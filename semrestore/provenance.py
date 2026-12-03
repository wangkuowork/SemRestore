"""Hash-bound JSON inputs and outputs for the core method."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping




def canonical_hash(payload) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_hashed_json(path: str | Path, payload: Mapping[str, Any]) -> str:
    value = Path(path)
    sidecar = value.with_suffix(value.suffix + ".sha256")
    if value.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite hashed JSON: {value}")
    content = dict(payload)
    digest = canonical_hash(content)
    value.parent.mkdir(parents=True, exist_ok=True)
    value.write_text(json.dumps(content, indent=2), encoding="utf-8")
    sidecar.write_text(digest + "\n", encoding="ascii")
    return digest


def read_hashed_json(path: str | Path) -> dict[str, Any]:
    value = Path(path)
    content = json.loads(value.read_text(encoding="utf-8"))
    sidecar = value.with_suffix(value.suffix + ".sha256")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Hashed JSON sidecar is missing: {sidecar}")
    if sidecar.read_text(encoding="ascii").strip() != canonical_hash(content):
        raise ValueError(f"Hashed JSON mismatch: {value}")
    return content
