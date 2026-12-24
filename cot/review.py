"""整条轨迹只做一次筛选，审核模型只能决定通过或拒收。"""
from dataclasses import dataclass
import json
from typing import Callable

from . import atomic_json, digest, encoded, log
from .client import ChatClient, call_validated, usage_total
from .lengths import measure


def validate_verdict(value, task_id):
    """审核回答只收任务编号和决定。改写、解释或答错题都按格式错误处理。"""
    if not isinstance(value, dict) or set(value) != {"task_id", "decision"}:
        raise ValueError("审核应只返回 task_id、decision")
    if value["task_id"] != task_id:
        raise ValueError("审核结果与当前任务不匹配")
    if value["decision"] not in ("APPROVED", "REJECTED"):
        raise ValueError("审核只能返回 APPROVED 或 REJECTED")
    return value


@dataclass(frozen=True)
class Reviewer:
    client: ChatClient
    prompt: str
    count: Callable[[str], int]

    def evaluate(self, ref, source, positions, records, args, stop):
        task_id, trajectory, hints, blocks, images = ref.review_input(source, positions)
        drafts = {r["slot_id"]: r["completion"]["thinking"] for r in records}
        candidates = [{**slot, "draft": drafts[slot["slot_id"]]} for slot in positions]
        lengths = measure(records, hints, self.count)
        payload = {"task_id": task_id, "source": args.source, "trajectory": trajectory,
                   "candidates": candidates, "lengths": lengths}
        # 筛选和旧版改写使用不同的审核缓存。即使自定义提示词没变，也只复用合成初稿。
        wire = encoded(payload)
        config = {"protocol": "filter_only", "reviewer": self.client.settings(),
                  "prompt_sha256": digest(self.prompt.encode()), "source_sha256": ref.sha256, "images": images}
        fingerprint = digest(encoded(config) + wire)
        path = args.output / ".checkpoints" / ref.key / "review" / f"{fingerprint}.json"

        if not args.no_resume and path.is_file():
            report = json.loads(path.read_bytes())
            value = validate_verdict(report["verdict"], task_id)
            log(f"{ref.key} 复用审核结果")
        else:
            log(f"{ref.key} 整条审核，{len(records)} 个位置，正文 {lengths['total_generated_tokens']} tokens")
            content = [{"type": "text", "text": wire.decode()}, *blocks,
                       {"type": "text", "text": "只返回 task_id 和 decision（APPROVED 或 REJECTED）的 JSON 对象。不要改写正文。"}]

            def decode(text):
                return validate_verdict(json.loads(text), task_id)

            value, response, attempts = call_validated(
                self.client, self.prompt, content, decode, f"{ref.key}/review", args.retries, stop)
            report = {**config, "lengths": lengths, "verdict": value,
                      "response_model": response.get("response_model"), "response_id": response.get("response_id"),
                      "attempts": attempts, "usage": usage_total(attempts)}
            atomic_json(path, report)
        log(f"{ref.key} {value['decision']}")
        return value["decision"]
