"""读写多轮 Claude stream 轨迹，保留已有思考和各轮的 token 提示。"""
from __future__ import annotations

import copy
import base64
from dataclasses import dataclass
import json
from functools import lru_cache
import subprocess
import tempfile
from pathlib import Path
import re


from . import digest, encoded, is_model


TURN_NAME = re.compile(r"turn_\d+\.stream\.jsonl")


def read_jsonl(path: Path) -> list[dict]:
    """用物理行号标出错误的位置。"""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if any(not line.strip() for line in lines):
        raise ValueError(f"Blank physical line in {path}; source line numbering would be ambiguous")
    records = []
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: invalid JSON: {error.msg}") from error
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{number}: expected one JSON object per line")
        records.append(record)
    return records


def read_events(path: Path) -> list[dict]:
    """检查事件结构。"""
    records = read_jsonl(path)
    if not records:
        raise ValueError(f"empty trajectory: {path}")
    for number, event in enumerate(records, 1):
        kind = event.get("type")
        if not isinstance(kind, str):
            raise ValueError(f"{path}:{number} is not a Claude stream event")
        if kind in ("assistant", "user") and not isinstance(event.get("message"), dict):
            raise ValueError(f"{path}:{number} has no valid message object")
    return records


def task_files(directory: Path) -> list[Path]:
    """轮次按数字排序，不能跳过缺失的历史。"""
    sources = list(directory.glob("turn_*.stream.jsonl"))
    if not sources or any(not TURN_NAME.fullmatch(path.name) for path in sources):
        raise ValueError("缺少完整的 turn_XX.stream.jsonl 轨迹文件")
    sources.sort(key=lambda path: int(path.name.split("_")[1].split(".")[0]))
    numbers = [int(path.name.split("_")[1].split(".")[0]) for path in sources]
    result_path = directory / "result.json"
    declared = json.loads(result_path.read_text(encoding="utf-8-sig")
                          ).get("agent_turns") if result_path.exists() else None
    if declared is not None and (type(declared) is not int or declared < 1):
        raise ValueError(f"Invalid agent_turns in {result_path}")
    expected = list(range(1, (declared if declared is not None else numbers[-1]) + 1))
    if numbers != expected:
        raise ValueError(f"Task {directory.name} is missing or repeats turn files; "
                         f"expected {expected}, found {numbers}")
    return sources


def snapshot_files(directory: Path) -> dict[str, Path]:
    """这些文件都会影响合成结果，续跑时要检查是否改过。"""
    files = list(directory.glob("turn_*.stream.jsonl"))
    files.extend(directory / name for name in ("task.json", "conversation.json", "agent_instructions.md", "result.json")
                 if (directory / name).is_file())
    return {path.name: path for path in sorted(files)}


def slots(events: list[dict]) -> list[dict]:
    """只补助手的空思考块，保留原有非空内容。"""
    found = []
    for row, event in enumerate(events):
        if event["type"] != "assistant":
            continue
        for index, block in enumerate(event["message"]["content"]):
            if isinstance(block, dict) and block.get("type") == "thinking" and not block.get("thinking"):
                found.append({"slot_id": f"line_{row + 1}_block_{index}",
                              "row": row, "block": index})
    return found


@lru_cache(maxsize=16)
def pdf_pages(data: str) -> tuple:
    """同一图纸会进入后续每一步的历史，只渲染一次，模型按页看图。"""
    with tempfile.TemporaryDirectory() as tmp:
        # CAD 图纸中有自定义字体，使用 Ghostscript 等比渲染，限制超大图幅的像素数。
        subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m",
                        "-dFIXEDMEDIA", "-dPDFFitPage", "-g1800x1800", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                        f"-sOutputFile={tmp}/page-%05d.png", "-"], input=base64.b64decode(data, validate=True), check=True)
        return tuple({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                      "data": base64.b64encode(page.read_bytes()).decode()}}
                     for page in sorted(Path(tmp).glob("page-*.png")))


def image_content(images):
    blocks, metadata = [], []
    for image in images:
        src = image["block"]["source"]
        data = base64.b64decode(src["data"], validate=True)
        blocks.extend([{"type": "text", "text": image["image_id"]}, {"type": "image", "media_type": src["media_type"], "data": data}])
        metadata.append({"image_id": image["image_id"], "sha256": digest(data), "bytes": len(data)})
    return blocks, metadata


def visible_blocks(content: list, images: list[dict]) -> list:
    """图片移到多模态输入，历史里只放对应编号。"""
    visible = []
    for raw in content:
        if not isinstance(raw, dict):
            visible.append(raw)
            continue
        block = copy.deepcopy(raw)
        if block.get("type") == "thinking":
            if block.get("thinking"):
                visible.append({"type": "provided_thinking", "text": block["thinking"]})
            continue
        if block.get("type") == "document":
            src = block["source"]
            if src["media_type"] != "application/pdf":
                raise ValueError(f"无法渲染附件：{src['media_type']}")
            visible.extend(visible_blocks(pdf_pages(src["data"]), images))
        elif block.get("type") == "image":
            image_id = f"image_{len(images) + 1}"
            images.append({"image_id": image_id, "block": block})
            visible.append({"type": "image_reference", "image_id": image_id})
        else:
            block.pop("signature", None)
            if isinstance(block.get("content"), list):
                block["content"] = visible_blocks(block["content"], images)
            visible.append(block)
    return visible


def observed(events: list[dict], images: list[dict], *, review=False) -> list[dict]:
    """只保留对话，避免重复发送运行统计和最终结果。"""
    history = []
    for line, event in enumerate(events, 1):
        if event.get("type") not in ("assistant", "user"):
            continue
        content = event.get("message", {}).get("content", [])
        if not isinstance(content, list):
            content = [{"type": "text", "text": str(content)}]
        if review and event["type"] == "assistant":
            content = [{"type": "empty_thinking", "block": index} if isinstance(b, dict)
                        and b.get("type") == "thinking" and not b.get("thinking") else b
                       for index, b in enumerate(content)]
        blocks = visible_blocks(content, images)
        if blocks:
            identity = {"message_id": event["message"].get("id")} if review else {}
            history.append({**identity, "source_line": line, "role": event["type"],
                            "synthetic_context": event.get("isSynthetic", False), "content": blocks})
    return history


def thinking_metadata(events: list[dict], slot: dict) -> dict:
    """累计估计取最后一次读数，不跨消息或会话相加。"""
    event = events[slot["row"]]
    message = event.get("message", {})
    updates = []
    for row in range(slot["row"] - 1, -1, -1):
        previous = events[row]
        if previous.get("type") in ("assistant", "user") or previous.get("subtype") == "init":
            break
        if previous.get("type") != "system" or previous.get("subtype") != "thinking_tokens":
            continue
        if event.get("session_id") and previous.get("session_id") != event["session_id"]:
            continue
        value = previous.get("estimated_tokens")
        if type(value) is int and value >= 0:
            updates.append((row + 1, value))
    block_count = sum(isinstance(block, dict) and block.get("type") == "thinking"
                      for block in message.get("content", []))
    return {
        "model": message.get("model"), "message_id": message.get("id"),
        "thinking_duration_ms": event.get("thinking_duration_ms"),
        "thinking_display": event.get("thinking_display"),
        "estimated_tokens": updates[0][1] if updates else None,
        "token_count_kind": "stream_estimate" if updates else "unavailable",
        "token_count_scope": "thinking_block" if block_count == 1 else "assistant_event",
        "thinking_blocks_in_event": block_count,
        "token_estimate_source": {
            "field": "system/thinking_tokens.estimated_tokens",
            "last_update_source_line": updates[0][0] if updates else None,
            "update_count": len(updates), "aggregation": "last_cumulative_value",
        },
    }


def task_context(directory):
    conversation_path = directory / "conversation.json"
    task_path = directory / "task.json"
    conversation = json.loads(conversation_path.read_text(encoding="utf-8-sig")) if conversation_path.exists() else []
    task = json.loads(task_path.read_text(encoding="utf-8-sig")) if task_path.exists() else {}
    instructions_path = directory / "agent_instructions.md"
    instructions = instructions_path.read_text(encoding="utf-8") if instructions_path.exists() else ""
    return task, conversation, instructions


def runtime_context(events):
    runtime_context = {}
    for event in reversed(events):
        if event.get("type") == "system" and event.get("subtype") == "init":
            runtime_context = {key: event[key] for key in
                               ("model", "claude_code_version", "tools", "skills", "output_style", "cwd", "sandbox_enabled")
                               if key in event}
            break
    return runtime_context


def request_for_slot(source: Path, events: list[dict], slot: dict, *,
                     turn_context: dict[Path, list[dict]] | None = None, dependent: bool = True) -> tuple[dict, list[dict]]:
    """只给出前面各轮、当前轮前缀和紧接的动作。"""
    directory = source.parent
    task, conversation, instructions = task_context(directory)
    turn_match = re.search(r"turn_(\d+)", source.name)
    turn_number = int(turn_match.group(1)) if turn_match else 1
    images: list[dict] = []
    earlier_rounds = []
    for path, previous_events in (turn_context or {}).items():
        if path == source:
            break
        earlier_rounds.append({"turn_file": path.name, "events": observed(previous_events, images)})
    # 同次回复的并行调用共用 message.id，即使中间穿插了工具返回也属于同一动作组。
    # 只取这组助手动作，不把未来的工具返回或另一条回复放入当前请求。
    message = events[slot["row"]]["message"]
    message_id = message.get("id")
    candidates = list(message["content"][slot["block"] + 1:])
    for event in events[slot["row"] + 1:]:
        if not message_id and (candidates or event["type"] in ("user", "result")):
            break
        if event["type"] != "assistant":
            continue
        if message_id and event["message"].get("id") != message_id:
            break
        candidates.extend(event["message"]["content"])
    # 同一回复偶尔还带单独的非空思考块，保留它的原文，但不能把它当作动作。
    next_action = [b for b in candidates if isinstance(b, dict) and b.get("type") in ("tool_use", "text")] or None
    payload = {
        "task_id": task.get("task_id", directory.name), "turn_file": source.name,
        "trajectory_format": "stream",
        "depends_on_previous_thinking": dependent,
        "task": task,
        "agent_instructions": instructions,
        "original_runtime_context": runtime_context(events[:slot["row"]]),
        "user_dialogue_before_this_turn": conversation[:2 * turn_number - 1],
        "earlier_turn_observations": earlier_rounds,
        "current_turn_observations": observed(events[:slot["row"]], images),
        "slot": {"slot_id": slot["slot_id"], "source_line": slot["row"] + 1,
                 "original_summary": "", "summary_characters": 0,
                 "original_thinking": thinking_metadata(events, slot),
                 "next_fixed_assistant_action": next_action},
        "constraint": "只补写这个位置；工具动作之后的结果没有提供，不得预测或编造。",
    }
    # 同一条消息也可能有多个思考块，只取当前块之前的部分。
    earlier_blocks = events[slot["row"]].get("message", {}).get("content", [])[:slot["block"]]
    if earlier_blocks:
        payload["same_message_earlier_blocks"] = visible_blocks(earlier_blocks, images)
    return payload, images


def verify(source: list[dict], output: list[dict]) -> dict:
    """逐块检查来源标记，并核对其他事件保持原样。"""
    if len(source) != len(output):
        raise ValueError("Source and output record counts differ")
    restored = copy.deepcopy(output)
    positions = slots(source)
    for slot in positions:
        block = restored[slot["row"]]["message"]["content"][slot["block"]]
        if not block.get("thinking") or block.get("simulation", {}).get("is_original_reasoning") is not False:
            raise ValueError(f"Unfilled or unlabelled slot: {slot['slot_id']}")
        original_block = source[slot["row"]]["message"]["content"][slot["block"]]
        unchanged_fields = {key: value for key, value in block.items()
                            if key not in ("thinking", "signature", "simulation")}
        original_fields = {key: value for key, value in original_block.items()
                           if key not in ("thinking", "signature", "simulation")}
        if unchanged_fields != original_fields or "signature" in block:
            raise ValueError(f"Unexpected block modification or stale signature: {slot['slot_id']}")
        restored[slot["row"]]["message"]["content"][slot["block"]] = copy.deepcopy(
            original_block)
    if restored != source:
        raise ValueError("Non-target content changed")
    return {"records": len(source), "filled_empty_blocks": len(positions),
            "remaining_empty_blocks": len(slots(output)), "other_content_unchanged": True}


def snapshot(directory: Path) -> str:
    return digest(encoded({name: digest(path.read_bytes()) for name, path in snapshot_files(directory).items()}))


@dataclass(frozen=True)
class StreamRef:
    source: Path
    sha256: str

    @property
    def key(self):
        return self.source.name

    def read(self):
        if snapshot(self.source) != self.sha256:
            raise ValueError(f"合成期间输入已变化：{self.source}")
        return {path: read_events(path) for path in task_files(self.source)}

    def positions(self, turns, target):
        # 同一任务的不同轮可能有相同的行号和块号，检查点也要区分轮次。
        return [{**slot, "turn": path.name, "slot_id": f"{path.stem}_{slot['slot_id']}", "source_kind": "missing"}
                for path, events in turns.items() for slot in slots(events)]

    def request(self, turns, slot, dependent):
        path = self.source / slot["turn"]
        payload, images = request_for_slot(path, turns[path], slot, turn_context=turns, dependent=dependent)
        return payload, *image_content(images)

    def review_input(self, turns, positions):
        task, conversation, instructions = task_context(self.source)
        images, history, hints = [], [], {}
        for slot in positions:
            events = turns[self.source / slot["turn"]]
            hints[slot["slot_id"]] = thinking_metadata(events, slot)
        for path, events in turns.items():
            # 空思考块在合成上下文里会被省略，审核时必须标出原行和块号。
            timeline = observed(events, images, review=True)
            history.append({"turn": path.name, "runtime": runtime_context(events), "events": timeline})
        trajectory = {"task": task, "conversation": conversation, "agent_instructions": instructions, "turns": history}
        return task.get("task_id", self.key), trajectory, hints, *image_content(images)

    def apply(self, turns, slot, text, model, generation_type):
        event = turns[self.source / slot["turn"]][slot["row"]]
        block = event["message"]["content"][slot["block"]]
        # 原签名不能移植到新文本上，只留下其摘要供追溯。
        signature = block.pop("signature", "")
        block["thinking"] = text
        # 输入已经去掉签名时，保留已有的摘要。
        original_hash = digest(signature.encode()) if signature else block.get("simulation", {}).get("original_signature_sha256")
        block["simulation"] = {"generation_type": generation_type, "generator_model": model,
                               "is_original_reasoning": False, "source_line": slot["row"] + 1,
                               "original_signature_sha256": original_hash}

    def save_bundle(self, source, output, positions, path):
        # 一道多轮题只写一份 JSON，轮次名作为键，事件仍按物理行顺序排列。
        turns = {file.name: events for file, events in output.items()}
        path.write_text(json.dumps(turns, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        restored = json.loads(path.read_bytes())
        for file, events in source.items():
            verify(events, restored[file.name])

    def save(self, source, output, positions, directory):
        checks = {}
        for path, events in output.items():
            target = directory / path.name
            with target.open("w", encoding="utf-8") as stream:
                for event in events:
                    stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            checks[path.name] = verify(source[path], read_events(target))
        return checks


def candidates(root, selected, skipped):
    """默认只选推荐目录 tasks 下本地已有的完整任务，明确报告还没下载好的轮次。"""
    if root.is_file():
        if not TURN_NAME.fullmatch(root.name):
            raise ValueError("Fable 输入应为任务目录或 turn_XX.stream.jsonl")
        root = root.parent
    if (root / "tasks").is_dir():
        root = root / "tasks"
    single = (root / "result.json").exists() or any(root.glob("turn_*.stream.jsonl"))
    directories = [root] if single else sorted(d for d in root.iterdir() if d.is_dir())
    for directory in directories:
        if not selected(directory.name):
            continue
        ref = StreamRef(directory, snapshot(directory))
        try:
            turns = ref.read()
        except ValueError as error:
            skipped[ref.key] = str(error)
            continue
        models = {event.get("model") for events in turns.values() for event in events
                  if event.get("subtype") == "init"}
        models.update(event["message"].get("model") for events in turns.values()
                      for event in events if event["type"] == "assistant")
        result = directory / "result.json"
        if result.is_file():
            models.add(json.loads(result.read_text(encoding="utf-8-sig")).get("model"))
        models.discard(None)
        if not models or not all(is_model(name, "fable52") for name in models):
            skipped[ref.key] = "无法确认整条轨迹均为 Fable 5.2"
            continue
        yield ref, turns
