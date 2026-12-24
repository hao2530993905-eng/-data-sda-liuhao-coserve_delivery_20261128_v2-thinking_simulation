"""检查调用官方 Codex 的参数、附件、用量和错误。测试不使用真实密钥或模型服务。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cot.client import CallError, ChatClient, call_validated
from cot.harness import command
from cot.token_tool import session
import run


class HarnessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = self.root / "model.env"
        self.env.write_text("OPENAI_MODEL=gpt-6.1-sol\nOPENAI_API_KEY=private-token\n"
                            "OPENAI_BASE_URL=https://example.test/v1\nOPENAI_REASONING_EFFORT=high\n")
        self.client = ChatClient.from_env(self.env, timeout=30)
        self.blocks = [{"type": "text", "text": "任务"},
                       {"type": "image", "media_type": "image/png", "data": b"first"},
                       {"type": "image", "media_type": "image/jpeg", "data": b"second"}]

    def test_defaults_and_explicit_codex_match(self):
        client = ChatClient.from_env(self.env, harness="codex", timeout=30)
        self.assertEqual(self.client.settings(), client.settings())
        self.assertEqual(client.harness, "codex")
        self.assertNotIn("private-token", str(client.settings()))
        with self.assertRaisesRegex(ValueError, "HARNESS"):
            ChatClient.from_env(self.env, harness="typo")

    def test_tokenizer_is_only_enabled_for_generation_and_images_are_attached(self):
        for review in (False, True):
            client = ChatClient.from_env(run.ROOT / "Qwen.env.example", review=review)
            client = replace(client, api_key="unshared-test-key")
            folder = self.root / str(review)
            work = folder / "work"
            work.mkdir(parents=True)
            cmd, env, inputs = command(client, folder, work, "合成", self.blocks)
            self.assertIn("tools.experimental_request_user_input.enabled=false", cmd)
            disabled = {cmd[i + 1] for i, part in enumerate(cmd) if part == "--disable"}
            self.assertTrue({"multi_agent", "multi_agent_v2", "goals", "shell_tool", "view_image"} <= disabled)
            self.assertNotIn(client.api_key, str(cmd))
            if review:
                self.assertEqual(cmd[:2], ["codex", "exec"])
                self.assertEqual(client.settings()["tools"], [])
            else:
                self.assertEqual(cmd[:2], ["codex", "app-server"])
                self.assertEqual(client.settings()["tools"], ["count_qwen4_tokens"])
                self.assertEqual([Path(i["path"]).read_bytes() for i in inputs[:-1]], [b"first", b"second"])
                self.assertEqual(inputs[-1]["text"], "合成\n\n任务")

    def test_tool_results_are_isolated_and_the_model_selects_the_version(self):
        # 交错发送用量和工具事件，模拟模型重写后仍选择前一版。
        events = [{"id": 1, "result": {}}, {"id": 2, "result": {"thread": {"id": "t"}}}]
        for idx, text in enumerate(("原文", "另一版正文"), 1):
            events.append({"method": "item/tool/call", "id": idx,
                           "params": {"tool": "count_qwen4_tokens", "arguments": {"text": text}}})
            events.append({"method": "thread/tokenUsage/updated", "params": {
                "tokenUsage": {"total": {"inputTokens": idx * 10, "outputTokens": idx * 5}}}})
        events += [{"method": "item/completed", "params": {"item": {"type": "agentMessage", "text": "SUBMIT_1"}}},
                   {"method": "turn/completed", "params": {"turn": {"status": "completed"}}}]
        proc = SimpleNamespace(stdin=StringIO(), stdout=map(json.dumps, events))
        with patch("cot.token_tool.qwen_counter", return_value=len):
            result = session(proc, self.client, [], "原摘要")
        requests = [json.loads(line) for line in proc.stdin.getvalue().splitlines()]
        config = requests[2]["params"]
        self.assertEqual([t["name"] for t in config["dynamicTools"]], ["count_qwen4_tokens"])
        self.assertFalse(config["allowProviderModelFallback"])
        self.assertEqual(result["text"], "原文")
        self.assertEqual(result["tokenizer"], {"counts": {"SUBMIT_1": 2, "SUBMIT_2": 5},
                                               "summary_tokens": 3, "submitted": "SUBMIT_1"})
        self.assertEqual(result["usage"], {"prompt_tokens": 20, "completion_tokens": 10})
        self.assertNotIn("另一版正文", str(result))

    def test_unmeasured_answer_is_a_format_error_and_can_retry(self):
        events = [{"method": "item/completed", "params": {"item": {"type": "agentMessage", "text": "SUBMIT_9"}}},
                  {"method": "turn/completed", "params": {"turn": {"status": "completed"}}}]
        proc = SimpleNamespace(stdin=StringIO(), stdout=map(json.dumps, events))
        invalid = session(proc, self.client, [], "")
        self.assertNotIn("text", invalid)
        with patch.object(ChatClient, "call", side_effect=[invalid, {"text": "提交的版本"}]), patch.object(Event, "wait"):
            text, _, attempts = call_validated(self.client, "", [], str, "test", 1, Event())
        self.assertEqual(text, "提交的版本")
        self.assertEqual([a["status"] for a in attempts], ["failed", "success"])

    def test_verbosity_precedence_and_login_mode(self):
        with patch.dict(os.environ, {"OPENAI_VERBOSITY": "medium"}):
            self.env.write_text("PROVIDER=codex\n")
            self.assertEqual(ChatClient.from_env(self.env).verbosity, "medium")
            self.env.write_text("PROVIDER=codex\nOPENAI_VERBOSITY=low\n")
            self.assertEqual(ChatClient.from_env(self.env).settings()["verbosity"], "low")
            self.env.write_text("PROVIDER=codex\nOPENAI_VERBOSITY=\n")
            client = ChatClient.from_env(self.env)
            self.assertNotIn("verbosity", client.settings())
            self.assertEqual(client.verbosity, "")
            self.env.write_text("PROVIDER=codex\nOPENAI_VERBOSITY=xhigh\n")
            with self.assertRaisesRegex(ValueError, "OPENAI_VERBOSITY"):
                ChatClient.from_env(self.env)

    def test_official_cli_gets_real_address_and_ordered_images(self):
        def execute(cmd, **params):
            self.assertEqual(cmd[:2], ["codex", "exec"])
            self.assertIn('base_url="https://example.test/v1"', str(cmd))
            self.assertIn('wire_api="responses"', str(cmd))
            self.assertIn('model_reasoning_effort="high"', cmd)
            self.assertIn("gpt-6.1-sol", cmd)
            self.assertNotIn("private-token", str(cmd))
            self.assertEqual(params["env"]["COT_MODEL_KEY"], "private-token")
            self.assertEqual(params["input"], "要求\n\n任务")
            pictures = [Path(cmd[i + 1]).read_bytes() for i, value in enumerate(cmd) if value == "--image"]
            self.assertEqual(pictures, [b"first", b"second"])
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text("最终结果")
            events = [{"type": "thread.started", "thread_id": "test-thread"},
                      {"type": "item.completed", "item": {"type": "agent_message", "text": "中间结果"}},
                      {"type": "turn.completed", "usage": {"input_tokens": 19, "cached_input_tokens": 3,
                                                            "output_tokens": 8}}]
            return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, events)))

        with patch("cot.harness.subprocess.run", side_effect=execute) as cli:
            result = self.client.call("要求", self.blocks)
        cli.assert_called_once()
        self.assertEqual(result["text"], "最终结果")
        self.assertEqual(result["response_id"], "test-thread")
        self.assertEqual(result["usage"], {"prompt_tokens": 19, "completion_tokens": 8})
        self.assertFalse(cli.call_args.kwargs["cwd"].exists())

    def test_parallel_sessions_have_their_own_credentials_and_directories(self):
        def execute(cmd, **params):
            name = params["input"].splitlines()[-1]
            self.assertEqual(params["env"]["COT_MODEL_KEY"], f"secret-{name}")
            self.assertIn(f'base_url="https://{name}.test"', str(cmd))
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text(name)
            return subprocess.CompletedProcess(cmd, 0, "")

        def job(name):
            client = replace(self.client, api_key=f"secret-{name}", base_url=f"https://{name}.test")
            return client.call("task", [{"type": "text", "text": name}])["text"]

        names = [f"test{i}" for i in range(6)]
        with patch("cot.harness.subprocess.run", side_effect=execute) as cli, ThreadPoolExecutor(6) as pool:
            self.assertEqual(list(pool.map(job, names)), names)
        self.assertEqual(len({item.kwargs["env"]["CODEX_HOME"] for item in cli.call_args_list}), 6)

    def test_failure_is_redacted_without_fallback_or_second_request(self):
        event = {"type": "turn.failed", "error": {"message": "403 private-token"}}
        with patch("cot.harness.subprocess.run", return_value=subprocess.CompletedProcess([], 1, json.dumps(event))) as cli:
            with self.assertRaisesRegex(RuntimeError, "403") as err:
                call_validated(self.client, "test", self.blocks, json.loads, "job", 2, Event())
        self.assertNotIn("private-token", str(err.exception))
        cli.assert_called_once()

    def test_empty_answer_and_timeout_are_failures(self):
        with patch("cot.harness.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "")):
            with self.assertRaisesRegex(CallError, "最终正文"):
                self.client.call("test", self.blocks)
        with patch("cot.harness.subprocess.run", side_effect=subprocess.TimeoutExpired("codex", 30)):
            with self.assertRaisesRegex(CallError, "30 秒"):
                self.client.call("test", self.blocks)

    def test_generation_and_review_both_use_codex_and_resume(self):
        source = self.root / "task.json"
        source.write_text(json.dumps({"id": "t", "model": "claude-opus-5-5", "messages": [
            {"role": "assistant", "content": "固定动作"}]}))
        review = self.root / "review.env"
        config = self.env.read_text()
        self.env.write_text(config + "OPENAI_VERBOSITY=high\n")
        review.write_text(config + "OPENAI_VERBOSITY=medium\n")
        args = ["--source", "opus55", "--input", str(source), "--env", str(self.env),
                "--review-env", str(review), "--output", str(self.root / "out")]
        replies = [{"task_id": "t", "slot_id": "message_0", "is_original_reasoning": False,
                    "generation_type": "simulated_opus55_thinking", "thinking": "正文"},
                   {"task_id": "t", "decision": "APPROVED"}]

        def execute(cmd, **params):
            self.assertEqual(cmd[:2], ["codex", "exec"])
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text(json.dumps(replies.pop(0)))
            return subprocess.CompletedProcess(cmd, 0, "")

        with patch("run.qwen_counter", return_value=len), patch("cot.harness.subprocess.run", side_effect=execute) as cli:
            self.assertEqual(run.main(args), 0)
            self.assertEqual(run.main(args + ["--harness", "codex", "--review-harness", "codex"]), 0)
        self.assertEqual(cli.call_count, 2)
        report = json.loads((self.root / "out/last_run.json").read_text())
        self.assertEqual(report["generator"]["harness"], "codex")
        self.assertEqual(report["reviewer"]["harness"], "codex")
        self.assertEqual(report["generator"]["verbosity"], "high")
        self.assertEqual(report["reviewer"]["verbosity"], "medium")
        self.assertIn('model_verbosity="high"', cli.call_args_list[0].args[0])
        self.assertIn('model_verbosity="medium"', cli.call_args_list[1].args[0])
        self.assertNotIn("private-token", str(report))
