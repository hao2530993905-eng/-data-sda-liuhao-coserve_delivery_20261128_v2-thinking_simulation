"""按原轨迹选择提示词，按 env 文件选择负责合成的模型。"""
import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path
import sys

from cot import ROOT, atomic_json, log, relative, msswift, stream
from cot.client import HARNESSES, ChatClient, read_env
from cot.lengths import qwen_counter
from cot.results import ReviewedSample, export_rows
from cot.pipeline import process_samples, request, render_prompt, slot_instructions
from cot.review import Reviewer

DATA = {"fable52": "data/fable52/tasks", "opus55": "data/opus55"}


def project_path(value):
    return (ROOT / value).resolve()


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", "--format", choices=DATA, required=True, help="原轨迹的模型")
    parser.add_argument("--env", "--env-file", type=project_path, default="Qwen.env", help="合成模型配置，默认 Qwen.env")
    parser.add_argument("--review-env", type=project_path, help="审核模型配置，覆盖合成配置中的 REVIEW_ENV")
    parser.add_argument("--harness", choices=HARNESSES, help="兼容原命令，生成和审核固定用 Codex")
    parser.add_argument("--review-harness", choices=HARNESSES, help="兼容原命令，审核固定用 Codex")
    parser.add_argument("--review-prompt", type=project_path, help="自定义整条轨迹审核提示词")
    parser.add_argument("--input", type=project_path, help="默认使用对应数据集")
    parser.add_argument("--output", type=project_path, help="结果目录，默认按来源和配置分开")
    parser.add_argument("--prompt", type=project_path, help="自定义提示词")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task", action="append", help="题号，可重复")
    group.add_argument("--task-pattern", help="题号通配符")
    group.add_argument("--all", action="store_true", help="全部匹配的任务")
    parser.add_argument("--exclude-task-pattern", action="append", default=[], help="排除题号通配符，可重复")
    parser.add_argument("--limit", type=int, help="最多处理多少条轨迹")
    parser.add_argument("--target", choices=["all", "missing", "summaries"], help="选择要写的位置")
    parser.add_argument("--images-root", type=project_path, help="Opus 图片包目录")
    parser.add_argument("--images-tar", type=project_path, help="Opus 图片归档")
    parser.add_argument("--workers", type=int, default=2, help="任务并发数，默认 2")
    parser.add_argument("--timeout", type=int, default=600, help="请求超时秒数")
    parser.add_argument("--retries", type=int, default=2, help="最终回答格式不符合要求时的重试次数")
    parser.add_argument("--max-output-tokens", type=int, help="生成输出预算，Codex 仅作为提示")
    parser.add_argument("--independent-thinking", dest="dependent", action="store_false", help="只看原始历史")
    parser.add_argument("--no-resume", action="store_true", help="忽略已有检查点")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="预检，不写结果、不调用模型")
    mode.add_argument("--preview", action="store_true", help="预览每条轨迹的首个请求，不调用模型")
    args = parser.parse_args(argv)
    if min(args.workers, args.timeout) < 1 or min(args.retries, args.max_output_tokens or 0) < 0:
        parser.error("并发和超时需为正数，重试次数和输出上限不能为负数")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 至少为 1")
    args.input = args.input or project_path(DATA[args.source])
    if args.review_env is None and args.env.is_file():
        review_path = read_env(args.env).get("REVIEW_ENV")
        if review_path:
            args.review_env = project_path(review_path)
    if (args.review_prompt or args.review_harness) and not args.review_env:
        parser.error("--review-prompt 和 --review-harness 需要同时指定审核模型")
    args.review_prompt = args.review_prompt or ROOT / "prompts/review.txt"
    args.prompt = args.prompt or ROOT / "prompts" / f"{args.source}.txt"
    args.generation_type = f"simulated_{args.source}_thinking"
    if args.source == "opus55":
        if args.input.is_dir():
            args.input /= msswift.OPUS_FILE
        args.target = args.target or "all"
        single = args.input.suffix.lower() == ".json"
    else:
        if args.target == "summaries" or args.images_root or args.images_tar:
            parser.error("Fable 只补空思考块，图片和 PDF 从轨迹中读取")
        args.target = "missing"
        single = args.input.is_file() or any(args.input.glob("turn_*.stream.jsonl"))
    if not args.input.exists():
        parser.error(f"未找到 {relative(args.input)}，请检查下载进度或 --input")
    if not (single or args.task or args.task_pattern or args.all or args.limit or args.dry_run):
        parser.error("批量生成请指定 --task、--task-pattern、--limit 或 --all")
    args.output = args.output or ROOT / "outputs" / args.source / args.env.stem
    base = args.input if args.input.is_dir() else args.input.parent
    if args.output == base or args.output in base.parents or args.output.is_file():
        parser.error("--output 需为独立结果目录")
    return args


def select(args):
    wanted = set(args.task or [])
    found, skipped, paths = set(), {}, set()
    refs = []
    counts = {"summaries": 0, "missing": 0}

    def selected(name):
        return ((not wanted or name in wanted)
                and (not args.task_pattern or fnmatchcase(name, args.task_pattern))
                and not any(fnmatchcase(name, pat) for pat in args.exclude_task_pattern))

    if args.source == "opus55":
        root = args.images_root or args.input.parent
        images = msswift.ImageStore(root, args.images_tar or root / "images.tar")
        candidates = msswift.candidates(args.input, selected, images, skipped)
    else:
        candidates = stream.candidates(args.input, selected, skipped)
    for ref, data in candidates:
        positions = ref.positions(data, args.target)
        found.add(ref.task_id if args.source == "opus55" else ref.key)
        refs.append(ref)
        counts["summaries"] += sum(s["source_kind"] == "summary" for s in positions)
        counts["missing"] += sum(s["source_kind"] == "missing" for s in positions)
        if args.source == "opus55" and (positions or args.review_env):
            history = data["messages"] if args.review_env else data["messages"][:positions[-1]["message_index"]]
            count = sum((msg.get("content") or "").count("<image>") for msg in history)
            paths.update(data.get("images", [])[:count])
        if len(refs) == args.limit:
            break
    if args.source == "fable52":
        for name, reason in skipped.items():
            log(f"跳过 {name}：{reason}")
    if wanted - found and not args.limit:
        raise ValueError(f"没有找到可处理的 {args.source} 任务：{sorted(wanted - found)}")
    if not refs:
        raise ValueError("没有匹配的完整轨迹，请检查下载进度、模型来源和任务范围")
    log(f"选中 {len(refs)} 条，扩写 {counts['summaries']} 处，补空 {counts['missing']} 处，跳过 {len(skipped)} 条")
    if paths:
        log(f"需要 {len(paths)} 张不同的图片")
        for path in sorted(paths):
            images.require(path)
    return refs, skipped


def main(argv=None):
    args = options(argv)
    log(f"来源 {args.source}，输入 {relative(args.input)}，输出 {relative(args.output)}")
    if args.review_env:
        log(f"正式运行时整条轨迹及图片将交给 {relative(args.review_env)} 审核")
    refs, skipped = select(args)
    if args.dry_run:
        return 0
    prompt = args.prompt.read_text(encoding="utf-8-sig")
    if args.preview:
        # 只预览时不需要密钥，但展示的提示词和输出上限要和生成时一致。
        config = read_env(args.env) if args.env.is_file() else {}
        response_format = config.get("OPENAI_RESPONSE_FORMAT")
        prompt = render_prompt(prompt, response_format, config.get("QWEN_TOKENIZER") == "1")
        if args.max_output_tokens is None:
            args.max_output_tokens = int(config.get("OPENAI_MAX_OUTPUT_TOKENS", 0))
        for ref in refs:
            data = ref.read()
            positions = ref.positions(data, args.target)
            if positions:
                payload, _, images = request(ref, data, positions[0], args)
                path = args.output / "previews" / f"{ref.key}.json"
                before, after = slot_instructions(prompt, payload, response_format)
                atomic_json(path, {"system_prompt": before, "payload": payload, "image_inputs": images,
                                   "final_instruction": after})
                log(f"预览 {relative(path)}")
        return 0
    client = ChatClient.from_env(args.env, harness=args.harness, timeout=args.timeout,
                                 max_output_tokens=args.max_output_tokens)
    args.max_output_tokens = client.max_output_tokens
    prompt = render_prompt(prompt, client.response_format, client.tokenizer_tool)
    log(f"配置 {relative(args.env)}，合成 {client.harness} → {client.settings()['model']}，并发 {args.workers}")
    if client.tokenizer_tool:
        # 并发开始前加载一次词表，所有会话和审核统计共用。
        qwen_counter()
        log("合成工具仅开放 count_qwen4_tokens，计数和重写由模型发起")
    reviewer = None
    if args.review_env:
        review_client = ChatClient.from_env(args.review_env, harness=args.review_harness or args.harness,
                                            timeout=args.timeout, review=True)
        review_prompt = args.review_prompt.read_text(encoding="utf-8-sig")
        reviewer = Reviewer(review_client, review_prompt, qwen_counter())
        log(f"审核 {review_client.harness} → {review_client.settings()['model']}，提示词 {relative(args.review_prompt)}")
    saved, rejected, failures = process_samples(refs, client, prompt, args, reviewer)
    report = {"source": args.source, "input": relative(args.input), "generator": client.settings(),
              "successful_samples": {key: relative(item.folder if isinstance(item, ReviewedSample) else item)
                                     for key, item in saved.items()},
              "reviewer": reviewer.client.settings() if reviewer else None,
              "rejected": rejected, "failures": failures, "skipped": skipped}
    if not failures and args.source == "opus55":
        directory = args.output / "accepted" if reviewer else args.output
        report["merged_output"] = relative(export_rows(refs, saved, args, directory))
        log(f"合并结果 {report['merged_output']}")
    atomic_json(args.output / "last_run.json", report)
    log(f"完成 {len(saved)}/{len(refs)}，拒收 {len(rejected)}，失败 {len(failures)}，详见 {relative(args.output / 'last_run.json')}")
    return int(bool(failures))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(f"错误：{error}")
