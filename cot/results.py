"""每条轨迹发布三个文件。审核只作筛选，训练正文始终来自合成初稿。"""
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

from . import atomic_json


@dataclass(frozen=True)
class ReviewedSample:
    folder: Path
    decision: str


def publish_reviewed(ref, source, draft, positions, decision, args):
    root = args.output / "results"
    root.mkdir(parents=True, exist_ok=True)
    folder = root / ref.key
    with tempfile.TemporaryDirectory(dir=args.output, prefix=".publishing-") as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        ref.save_bundle(source, draft, positions, stage / "qwen.json")
        # 拒收也保留初稿供回查，另外两个文件只记状态。
        status = {"APPROVED": "accept", "REJECTED": "reject"}[decision]
        (stage / "reviewer.json").write_text(json.dumps({"status": status}) + "\n", encoding="utf-8")
        (stage / "slot_id.txt").write_text(status + "\n", encoding="utf-8")
        ref.read()
        # 全部写完并校验后才替换本题的旧结果，不覆盖同名的其他目录。
        old = Path(tmp) / "previous"
        if folder.exists():
            if folder.is_symlink() or set(p.name for p in folder.iterdir()) != {p.name for p in stage.iterdir()}:
                raise ValueError(f"结果目录有其他内容，未覆盖：{folder}")
            folder.rename(old)
        try:
            stage.rename(folder)
        except OSError:
            if old.exists():
                old.rename(folder)
            raise
    return ReviewedSample(folder, decision)


def export_rows(refs, saved, args, directory):
    """只合并此次选择的行，顺序与输入一致。单条 JSON 另存一份方便查看。"""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{args.source}_with_thinking.jsonl"
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        merged = Path(tmp) / target.name
        with merged.open("wb") as f:
            for ref in refs:
                if ref.key not in saved:
                    continue
                ref.read()
                sample = saved[ref.key]
                if isinstance(sample, ReviewedSample):
                    row = json.loads((sample.folder / "qwen.json").read_bytes())
                    f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                else:
                    f.write((sample / "sample.jsonl").read_bytes())
        merged.replace(target)
    if args.input.suffix.lower() == ".json":
        if saved:
            atomic_json(target.with_suffix(".json"), json.loads(target.read_bytes()))
        else:
            target.with_suffix(".json").unlink(missing_ok=True)
    return target
