"""用模拟的 Codex 答复验证整条审核和训练结果之间的边界。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from cot.client import ChatClient
from cot.lengths import measure
from cot.review import validate_verdict


def verdict(task, decision="APPROVED"):
    return {"task_id": task, "decision": decision}


class ProtocolTests(unittest.TestCase):
    def test_only_binary_decisions_for_this_task_are_valid(self):
        for decision in ("APPROVED", "REJECTED"):
            value = verdict("t", decision)
            self.assertEqual(validate_verdict(value, "t"), value)
        for invalid in [None, {"task_id": "t"}, verdict("other"), verdict("t", "REVISED"),
                        {**verdict("t"), "revisions": []}, {**verdict("t"), "revised_thinking": "新正文"},
                        {**verdict("t", "REJECTED"), "reason": "理由"}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_verdict(invalid, "t")

    def test_reference_only_for_real_summary_or_scoped_estimate(self):
        records = [{"slot_id": key, "original_summary": "摘要" if key == "a" else "",
                    "completion": {"thinking": "四个字符"}} for key in "abcde"]
        hint = {"token_count_scope": "thinking_block", "token_count_kind": "stream_estimate", "estimated_tokens": 8}
        hints = {"b": hint, "c": {**hint, "token_count_scope": "assistant_event"},
                 "d": {**hint, "estimated_tokens": 0}}
        result = measure(records, hints, len)
        self.assertEqual([p["ratio"] for p in result["positions"]], [2, 0.5, None, None, None])
        self.assertEqual(result["total_generated_tokens"], 20)


class ReviewPipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.drafts = []
        self.reviews = []
        self.responses = []
        case = self

        def answer(client, prompt, blocks):
            payload = json.loads(blocks[0]["text"])
            if client.model == "writer":
                case.drafts.append(payload)
                return {"text": "初稿" + payload["slot"]["slot_id"]}
            case.reviews.append((payload, blocks[1:-1]))
            return {"text": json.dumps(case.responses.pop(0))}

        stub = patch.object(ChatClient, "call", answer)
        stub.start()
        self.addCleanup(stub.stop)
        for name, mode in [("writer", "plain"), ("reviewer", "json_object")]:
            (self.root / f"{name}.env").write_text(
                f"HARNESS=codex\nOPENAI_API_KEY=secret-{name}\nOPENAI_BASE_URL=https://example.test/v1\n"
                f"OPENAI_MODEL={name}\nOPENAI_RESPONSE_FORMAT={mode}\n")
        self.path = self.root / "batch.jsonl"
        self.row = {"id": "a", "model": "claude-opus-5-5", "messages": [
            {"role": "user", "content": "需求"},
            {"role": "assistant", "content": "<think>原摘要</think>\n操作"},
            {"role": "tool", "content": "测量 <image>"},
            {"role": "assistant", "content": "最终回复"}], "images": ["a.png"]}
        (self.root / "a.png").write_bytes(b"image")
        self.path.write_text(json.dumps(self.row) + "\n")
        self.cmd = ["--source", "opus55", "--input", str(self.path), "--all", "--workers", "1",
                    "--output", str(self.out), "--env", str(self.root / "writer.env"),
                    "--review-env", str(self.root / "reviewer.env"), "--retries", "0"]
        self.merged = self.out / "accepted/opus55_with_thinking.jsonl"
        count = patch("run.qwen_counter", return_value=len)
        count.start()
        self.addCleanup(count.stop)

    def test_verbosity_only_invalidates_the_affected_stage(self):
        self.responses.extend([verdict("a"), verdict("a")])
        writer, reviewer = self.root / "writer.env", self.root / "reviewer.env"
        writer_config, reviewer_config = writer.read_text(), reviewer.read_text()
        # 初稿固定不变，调整合成档位后仍可复用相同正文的审核结果。
        for draft_level, review_level, expected in [("low", "low", (2, 1)), ("low", "medium", (2, 2)),
                                                    ("high", "medium", (4, 2))]:
            writer.write_text(writer_config + f"OPENAI_VERBOSITY={draft_level}\n")
            reviewer.write_text(reviewer_config + f"OPENAI_VERBOSITY={review_level}\n")
            self.assertEqual(run.main(self.cmd), 0)
            self.assertEqual((len(self.drafts), len(self.reviews)), expected)

    def test_one_review_preserves_all_drafts_and_separates_caches(self):
        self.responses.append(verdict("a"))
        self.assertEqual(run.main(self.cmd), 0)
        self.assertEqual(run.main(self.cmd), 0)
        self.assertEqual((len(self.drafts), len(self.reviews)), (2, 1))
        request, attachments = self.reviews[0]
        self.assertEqual(len(attachments), 2)
        self.assertEqual(len(request["candidates"]), 2)
        self.assertEqual(request["trajectory"]["messages"], self.row["messages"])
        self.assertEqual(request["lengths"]["positions"][0]["reference_tokens"], 3)
        self.assertEqual(request["lengths"]["positions"][1]["ratio"], None)
        row = json.loads(self.merged.read_bytes())
        self.assertEqual(row["messages"][1]["content"], "<think>\n初稿message_1\n</think>\n操作")
        self.assertEqual(row["messages"][3]["content"], "<think>\n初稿message_3\n</think>\n最终回复")
        self.assertEqual(json.loads(self.path.read_bytes()), self.row)
        folder = self.out / "results/a_row_000001"
        self.assertEqual({f.name for f in folder.iterdir()}, {"qwen.json", "reviewer.json", "slot_id.txt"})
        self.assertEqual(row, json.loads((folder / "qwen.json").read_bytes()))
        self.assertEqual(json.loads((folder / "reviewer.json").read_bytes()), {"status": "accept"})
        self.assertEqual((folder / "slot_id.txt").read_text().strip(), "accept")
        for path in self.out.rglob("*.json"):
            self.assertNotIn("secret-", path.read_text())
        custom = self.root / "other.txt"
        custom.write_text("另一份审核规则")
        self.responses.append(verdict("a"))
        self.assertEqual(run.main(self.cmd + ["--review-prompt", str(custom)]), 0)
        self.assertEqual((len(self.drafts), len(self.reviews)), (2, 2))
        self.assertIn("初稿message_1", self.merged.read_text())

    def test_new_rejection_removes_previously_accepted_row_without_regenerating(self):
        self.responses.extend([verdict("a"), verdict("a", "REJECTED")])
        self.assertEqual(run.main(self.cmd), 0)
        folder = self.out / "results/a_row_000001"
        draft = (folder / "qwen.json").read_bytes()
        self.assertTrue(self.merged.read_bytes())
        custom = self.root / "strict.txt"
        custom.write_text("按新标准筛选")
        self.assertEqual(run.main(self.cmd + ["--review-prompt", str(custom)]), 0)
        self.assertEqual((len(self.drafts), len(self.reviews)), (2, 2))
        self.assertEqual((folder / "qwen.json").read_bytes(), draft)
        self.assertEqual((folder / "slot_id.txt").read_text().strip(), "reject")
        self.assertEqual(json.loads((folder / "reviewer.json").read_bytes()), {"status": "reject"})
        self.assertEqual(self.merged.read_bytes(), b"")

    def test_rejected_rows_excluded_and_not_retried(self):
        self.path.write_text("\n".join(json.dumps({**self.row, "id": key}) for key in "abc"))
        self.responses.extend([verdict("a"), verdict("b", "REJECTED"), verdict("c")])
        self.assertEqual(run.main(self.cmd), 0)
        self.assertEqual(run.main(self.cmd), 0)
        self.assertEqual(len(self.reviews), 3)
        self.assertEqual([json.loads(line)["id"] for line in self.merged.read_text().splitlines()], ["a", "c"])
        report = json.loads((self.out / "last_run.json").read_bytes())
        self.assertEqual(list(report["rejected"]), ["b_row_000002"])
        self.assertFalse(report["failures"])
        for key, status in [("b_row_000002", "reject"), ("c_row_000003", "accept")]:
            folder = self.out / "results" / key
            self.assertEqual({p.name for p in folder.iterdir()}, {"qwen.json", "reviewer.json", "slot_id.txt"})
            self.assertEqual(json.loads((folder / "reviewer.json").read_bytes()), {"status": status})
            self.assertEqual((folder / "slot_id.txt").read_text().strip(), status)
            self.assertIn("初稿", (folder / "qwen.json").read_text())

    def test_invalid_verdict_never_publishes_and_only_reviewer_retries(self):
        self.responses.append({**verdict("a", "REVISED"),
                               "revisions": [{"slot_id": "message_1", "revised_thinking": "改写正文"}]})
        self.assertEqual(run.main(self.cmd), 1)
        self.assertFalse(self.merged.exists())
        self.assertFalse((self.out / "accepted").exists())
        self.assertFalse((self.out / "results").exists())
        self.responses.append(verdict("a"))
        self.assertEqual(run.main(self.cmd), 0)
        self.assertEqual((len(self.drafts), len(self.reviews)), (2, 2))
        self.assertNotIn("改写正文", self.merged.read_text())
