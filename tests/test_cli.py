"""从统一入口验证模型选择、双轮历史、来源隔离和续跑。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cot.pipeline import parse_completion
from cot.client import ChatClient
from cot import ROOT
import run



class CommandTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.out = self.root / "out"
        # 用公开模板测试配置，避免测试依赖开发者的本机密钥和模型选择。
        self.qwen = ROOT / "Qwen.env.example"
        self.review = self.root / "review.env"
        self.review.write_text("OPENAI_MODEL=test-reviewer\nOPENAI_API_KEY=test-key\nOPENAI_BASE_URL=http://127.0.0.1:1/v1")
        counter = patch("run.qwen_counter", return_value=len)
        counter.start()
        self.addCleanup(counter.stop)

    def stream_task(self, name, model, turns=1):
        path = self.root / "tasks" / name
        path.mkdir(parents=True)
        (path / "result.json").write_text(json.dumps({"model": model, "agent_turns": turns}))
        for i in range(1, turns + 1):
            events = [{"type": "system", "subtype": "init", "model": model},
                      {"type": "assistant", "message": {"model": model, "content": [
                          {"type": "thinking", "thinking": "", "signature": "old"},
                          {"type": "text", "text": f"answer{i}"}]}}]
            (path / f"turn_{i:02d}.stream.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        return path

    def test_defaults_and_paths_are_project_relative(self):
        cmd = ["--source", "fable52", "--input", str(self.root), "--dry-run", "--output", "outputs/test"]
        self.assertEqual(run.options(cmd).env, ROOT / "Qwen.env")
        args = run.options(cmd + ["--env", str(self.qwen)])
        self.assertEqual(args.review_env, ROOT / "Review.env")
        self.assertEqual(args.prompt, ROOT / "prompts/fable52.txt")
        self.assertEqual(args.output, ROOT / "outputs/test")
        self.assertEqual(ChatClient.from_env(args.env).response_format, "plain")
        self.assertEqual(ChatClient.from_env(args.env).model, "qwen4-local")

    def test_multiturn_fable_and_skipped_tasks(self):
        self.stream_task("a", "claude-fable-5-2", 2)
        self.stream_task("b", "claude-opus-5-5")
        self.stream_task("c", "claude-fable-5-2", 2).joinpath("turn_02.stream.jsonl").unlink()
        cmd = ["--source", "fable52", "--input", str(self.root), "--output", str(self.out),
               "--env", str(self.qwen), "--review-env", str(self.review), "--all"]
        requests, reviews = [], []

        def fake(prompt, blocks):
            payload = json.loads(blocks[0]["text"])
            if "candidates" in payload:
                reviews.append(payload)
                return {"text": json.dumps({"task_id": "a", "decision": "APPROVED"})}
            self.assertIn("Fable 5.2", prompt)
            self.assertNotIn("Return only valid JSON", prompt)
            requests.append(payload)
            return {"text": '检查 "尺寸" 和单位。'}

        with patch.object(ChatClient, "call", side_effect=fake):
            self.assertEqual(run.main(cmd + ["--dry-run"]), 0)
            self.assertFalse(self.out.exists())
            self.assertEqual(run.main(cmd + ["--preview"]), 0)
            self.assertFalse(requests)
            self.assertEqual(run.main(cmd), 0)
            self.assertEqual(run.main(cmd), 0)
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(reviews), 1)
        self.assertEqual(len(reviews[0]["trajectory"]["turns"]), 2)
        self.assertNotIn("signature", str(reviews))
        self.assertEqual(len(reviews[0]["lengths"]["positions"]), 2)
        folder = self.out / "results/a"
        self.assertEqual({p.name for p in folder.iterdir()}, {"qwen.json", "reviewer.json", "slot_id.txt"})
        draft = json.loads((folder / "qwen.json").read_bytes())
        self.assertEqual(json.loads((folder / "reviewer.json").read_bytes()), {"status": "accept"})
        self.assertEqual((folder / "slot_id.txt").read_text().strip(), "accept")
        for turn in ("turn_01.stream.jsonl", "turn_02.stream.jsonl"):
            original = draft[turn][1]["message"]["content"][0]
            self.assertEqual(original["simulation"]["generator_model"], "qwen4-local")
            self.assertTrue(original["simulation"]["original_signature_sha256"])
            self.assertEqual(original["thinking"], '检查 "尺寸" 和单位。')
        report = json.loads((self.out / "last_run.json").read_bytes())
        self.assertEqual(set(report["skipped"]), {"b", "c"})
        self.assertEqual(list(report["successful_samples"]), ["a"])

    def test_only_opus_rows_in_mixed_jsonl(self):
        rows = [{"id": str(i), "model": model, "messages": [{"role": "assistant", "content": "answer"}]}
                for i, model in enumerate(["claude-opus-5-5", "minimax-m4", "claude-fable-5-2", None])]
        path = self.root / "mixed.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        responses = [{"text": "确认交付。"},
                     {"text": '{"task_id":"0","decision":"APPROVED"}'}]
        with patch.object(ChatClient, "call", side_effect=responses) as call:
            run.main(["--source", "opus55", "--input", str(path), "--output", str(self.out),
                      "--env", str(self.qwen), "--review-env", str(self.review), "--all"])
        self.assertEqual(call.call_count, 2)
        self.assertEqual(json.loads((self.out / "accepted/opus55_with_thinking.jsonl").read_bytes())["id"], "0")

    def test_codex_uses_cli_with_images_in_ephemeral_directory(self):
        path = self.root / "cli.env"
        path.write_text("PROVIDER=codex\nCODEX_MODEL=test-model\n")
        client = ChatClient.from_env(path)

        def fake(cmd, **options):
            self.assertIn("--ephemeral", cmd)
            self.assertIn("read-only", cmd)
            self.assertIn("test-model", cmd)
            self.assertEqual(Path(cmd[cmd.index("--image") + 1]).read_bytes(), b"image")
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text("answer")
            return subprocess.CompletedProcess(cmd, 0)

        blocks = [{"type": "text", "text": "image_1"},
                  {"type": "image", "media_type": "image/png", "data": b"image"}]
        with patch("cot.harness.subprocess.run", side_effect=fake):
            self.assertEqual(client.call("test", blocks)["text"], "answer")

    def test_plain_response_does_not_accept_wrappers(self):
        for text in ["", "<think>test</think>", '{"thinking":"test"}', "```example```"]:
            with self.assertRaises(ValueError):
                parse_completion(text, {}, "plain")

    def test_missing_config_never_uses_another_key(self):
        with self.assertRaises(FileNotFoundError):
            ChatClient.from_env(self.root / "missing.env")
