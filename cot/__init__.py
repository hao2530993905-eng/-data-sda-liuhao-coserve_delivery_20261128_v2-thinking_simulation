"""轨迹合成共用的路径和序列化约定。"""
from datetime import datetime
import hashlib
import os
import tempfile
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def encoded(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_model(name, source):
    normalized = re.sub(r"[-_. ]", "", name.lower()).split("/")[-1].removeprefix("claude")
    return normalized == source


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def relative(path):
    return os.path.relpath(path, ROOT)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())
    os.replace(f.name, path)
