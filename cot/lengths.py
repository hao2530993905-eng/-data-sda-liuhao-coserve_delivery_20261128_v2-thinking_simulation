"""只统计 CoT 正文长度，不按阈值做质量判断。"""
import ast
from functools import cache

from . import ROOT


@cache
def qwen_counter():
    """从本机 Qwen4 读取原生分词规则和词表，无需加载权重或启动推理服务。"""
    try:
        from tiktoken import Encoding
        from tiktoken.load import load_tiktoken_bpe
    except ImportError:
        raise RuntimeError("Qwen4 分词需要 tiktoken，请先运行 bash setup.sh，然后用 .venv/bin/python 启动") from None

    folder = ROOT / "models/Qwen4-35B-A3B"
    # 仅读取 pat_str 的字符串常量，避免执行模型目录中的 Python 代码。
    tree = ast.parse((folder / "tokenization_qwen4.py").read_text(encoding="utf-8"))
    pattern = next(ast.literal_eval(node.value) for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pat_str"
                                                         for t in node.targets))
    tokenizer = Encoding(name="qwen4", pat_str=pattern, special_tokens={},
                         mergeable_ranks=load_tiktoken_bpe(str(folder / "tiktoken.model")))
    return lambda text: len(tokenizer.encode_ordinary(text))


def measure(records, hints, count):
    """仅有可用的单块参考值时才计算倍率，区分原摘要实测值和流式估计。"""
    rows = []
    for record in records:
        slot_id = record["slot_id"]
        generated = count(record["completion"]["thinking"])
        reference, kind = None, None
        if record["original_summary"].strip():
            reference = count(record["original_summary"])
            kind = "qwen4_summary"
        elif slot_id in hints:
            hint = hints[slot_id]
            if (hint["token_count_kind"] == "stream_estimate" and hint["token_count_scope"] == "thinking_block"
                    and (hint["estimated_tokens"] or 0) > 0):
                reference = hint["estimated_tokens"]
                kind = "fable_stream_estimate"
        rows.append({"slot_id": slot_id, "generated_tokens": generated, "reference_tokens": reference,
                     "reference_kind": kind, "ratio": round(generated / reference, 4) if reference else None})
    return {"tokenizer": "Qwen4-35B-A3B", "total_generated_tokens": sum(r["generated_tokens"] for r in rows),
            "positions": rows}
