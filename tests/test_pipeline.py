"""检查来源筛选、历史边界、接口参数和断点续跑。"""
import copy
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from cot.pipeline import parse_completion
from cot import pipeline as runner
from cot.msswift import (ImageStore, SampleRef, digest, matches_source,
                         request_for_slot, set_thinking,
                         slots, split_thinking, validate, verify)
from cot.client import CallError, ChatClient, usage_total


GENERATION_TYPE = "simulated_opus55_thinking"


def fixture():
    return {"id": "hard100-test", "messages": [
        {"role": "system", "content": "CAD instructions"},
        {"role": "user", "content": "Make a window"},
        {"role": "assistant", "content": "<think>\nORIGINAL_SUMMARY\n</think>\n\nInspect geometry",
         "reasoning_content": "ORIGINAL_SUMMARY", "tool_calls": [{"id": "toolu_test_1", "type": "function",
                                                                  "function": {"name": "Bash", "arguments": '{"command":"inspect"}'}}]},
        {"role": "tool", "tool_call_id": "toolu_test_1", "content": "FIRST_OBSERVATION <image>"},
        {"role": "assistant", "content": "\n  Build window", "reasoning_content": "", "tool_calls": [
            {"id": "toolu_test_2", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"build"}'}}]},
        {"role": "tool", "tool_call_id": "toolu_test_2", "content": "FUTURE_OBSERVATION <image>"},
        {"role": "assistant", "content": "FUTURE_FINAL_ANSWER", "reasoning_content": ""}],
        "tools": [{"type": "function", "function": {"name": "Bash"}}],
        "images": ["images/train2_opus55/hard100-test/first.png", "images/train2_opus55/hard100-test/future.png"]}


def completion(payload, text="当前执行位置的模拟任务分析"):
    return {"task_id": payload["task_id"], "slot_id": payload["slot"]["slot_id"],
            "generation_type": GENERATION_TYPE, "is_original_reasoning": False, "thinking": text}


class OpusAdapterTests(unittest.TestCase):
    def test_fill_and_verify_never_add_message_fields(self):
        source = fixture()
        position = slots(source)[0]
        output = copy.deepcopy(source)
        set_thinking(output, position, "replacement")
        output["messages"][position["message_index"]]["simulation"] = {"extra": True}
        with self.assertRaisesRegex(ValueError, "field names changed"):
            verify(source, output, [position])
        missing = copy.deepcopy(source)
        del missing["messages"][position["message_index"]]["content"]
        before = copy.deepcopy(missing)
        with self.assertRaisesRegex(ValueError, "content field"):
            set_thinking(missing, position, "replacement")
        self.assertEqual(missing, before)

    def test_clean_inline_only_rows_keep_exact_suffix_and_empty_tool_call_format(self):
        source = fixture()
        for message in source["messages"]:
            message.pop("reasoning_content", None)
        source["messages"][4]["content"] = ""
        source["messages"][6]["content"] = "<think>\nold\n</think>\n\n  Final answer  \n"
        for mode in ("all", "missing", "summaries"):
            with self.subTest(mode=mode):
                positions = slots(source, mode)
                output = copy.deepcopy(source)
                expected = copy.deepcopy(source)
                for position in positions:
                    set_thinking(output, position, "expanded text")
                    i = position["message_index"]
                    suffix = {2: "\n\nInspect geometry", 4: "", 6: "\n\n  Final answer  \n"}[i]
                    expected["messages"][i]["content"] = "<think>\nexpanded text\n</think>" + suffix
                self.assertEqual(output, expected)
                verify(source, output, positions)
        output["messages"][2]["content"] = output["messages"][2]["content"].replace("\n\n", "\n")
        with self.assertRaisesRegex(ValueError, "Action text changed"):
            verify(source, output, positions)

    def test_context_excludes_current_result_future_messages_and_images(self):
        record = fixture()
        validate(record)
        first, paths = request_for_slot(record, slots(record)[0], depends_on_previous=True)
        text = json.dumps(first)
        self.assertIn("ORIGINAL_SUMMARY", text)
        self.assertNotIn("FIRST_OBSERVATION", text)
        self.assertNotIn("FUTURE_", text)
        self.assertEqual(paths, [])
        second, paths = request_for_slot(record, slots(record)[1], depends_on_previous=True)
        self.assertIn("FIRST_OBSERVATION", json.dumps(second))
        self.assertNotIn("FUTURE_", json.dumps(second))
        self.assertEqual(paths, record["images"][:1])
        self.assertNotIn("<image>", json.dumps(second))

    def test_target_modes_and_two_reasoning_representations_preserve_action_whitespace(self):
        source = fixture()
        self.assertEqual(len(slots(source, "summaries")), 1)
        self.assertEqual(len(slots(source, "missing")), 2)
        output = copy.deepcopy(source)
        for position in slots(source):
            set_thinking(output, position, "新的说明")
        self.assertEqual(verify(source, output, slots(source))["filled_positions"], 3)
        self.assertEqual(split_thinking(output["messages"][4])[1], "\n  Build window")
        output["messages"][3]["content"] = "changed observation"
        with self.assertRaisesRegex(ValueError, "Non-target"):
            verify(source, output, slots(source))

    def test_source_selection_excludes_unverified_rows_in_mixed_data(self):
        record = fixture()
        self.assertTrue(matches_source(record, False))
        record["images"] = []
        self.assertFalse(matches_source(record, False))
        self.assertTrue(matches_source(record, True))
        record["model"] = "minimax-m4"
        self.assertFalse(matches_source(record, True))
        record["model"] = "claude-fable-5-2"
        self.assertFalse(matches_source(record, False))
        record["model"] = "claude-opus-5-5"
        self.assertTrue(matches_source(record, False))

    def test_mismatched_summary_or_image_mapping_is_rejected(self):
        record = fixture()
        record["messages"][2]["reasoning_content"] = "not the inline summary"
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate(record)
        record = fixture()
        record["images"] = []
        with self.assertRaisesRegex(ValueError, "count"):
            validate(record)

    def test_completion_requires_matching_identity_and_synthetic_provenance(self):
        payload, _ = request_for_slot(fixture(), slots(fixture())[0], depends_on_previous=True)
        payload["generation_type"] = GENERATION_TYPE
        value = completion(payload)
        self.assertEqual(parse_completion(json.dumps(value), payload), value["thinking"])
        for field, invalid in [("is_original_reasoning", True), ("slot_id", "another"), ("thinking", "")]:
            wrong = {**value, field: invalid}
            with self.assertRaises(ValueError):
                parse_completion(json.dumps(wrong), payload)

    def test_tar_images_are_read_without_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = fixture()["images"][0]
            data = b"test-image-bytes"
            archive = root / "images.tar"
            with tarfile.open(archive, "w") as stream:
                info = tarfile.TarInfo(image)
                info.size = len(data)
                stream.addfile(info, io.BytesIO(data))
            store = ImageStore(root, archive)
            store.require(image)
            self.assertEqual(store.read(image), data)
            blocks, metadata = store.content([image])
            self.assertEqual(blocks[1]["media_type"], "image/png")
            self.assertEqual(blocks[1]["data"], data)
            self.assertEqual(metadata[0]["sha256"], digest(data))
            self.assertFalse((root / "images").exists())


class OpusRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source.json"
        self.original = fixture()
        self.raw = json.dumps(self.original).encode()
        self.source.write_bytes(self.raw)
        for image in self.original["images"]:
            path = self.root / image
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"image " + image.encode())
        self.ref = SampleRef(self.source, 1, 0, len(self.raw), digest(
            self.raw), self.original["id"], ImageStore(self.root, None))
        self.connection = ChatClient("test-secret", "http://example.test/v1", "gpt-test")
        self.args = SimpleNamespace(output=self.root / "output", target="all", no_resume=False,
                                    dependent=True, retries=0, generation_type=GENERATION_TYPE, max_output_tokens=0)
        self.calls = []

    def fake_call(self, prompt, content):
        payload = json.loads(content[0]["text"])
        self.calls.append(payload)
        return {"text": json.dumps(completion(payload, "GENERATED_" + payload["slot"]["slot_id"])),
                "response_model": "gpt-test", "response_id": "resp-test", "wall_seconds": 0.01,
                "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                          "completion_tokens_details": {"reasoning_tokens": 2}}}

    def test_opus_instructions_keep_the_same_length_rules_in_both_formats(self):
        for filename in ("opus55.txt", "opus55.zh-CN.txt"):
            template = (run.ROOT / "prompts" / filename).read_text()
            for mode in ("json_object", "plain"):
                prompt = runner.render_prompt(template, mode)
                for size in (0, 1201):
                    with self.subTest(filename=filename, mode=mode, size=size):
                        payload = {"slot": {"summary_characters": size}}
                        before, after = runner.slot_instructions(prompt, payload, mode)
                        self.assertNotIn("{{", before + after)
                        self.assertIn("CoT", before)
                        self.assertIn("slot.original_summary", after)
                        self.assertIn("three times" if filename == "opus55.txt" else "3 倍", after)
                        self.assertNotIn("750", before + after)
                        self.assertEqual(re.findall(r"\d+,\d{3}", after), ["1,000", "2,000", "5,000", "15,000"])
                        self.assertNotRegex(before + after, r"\d+\s*[–-]\s*\d+")
                        self.assertEqual('"thinking"' in after, mode == "json_object")

    def test_fable_uses_the_recorded_length_without_opus_thresholds(self):
        for filename in ("fable52.txt", "fable52.zh-CN.txt"):
            template = (run.ROOT / "prompts" / filename).read_text()
            for mode in ("json_object", "plain"):
                with self.subTest(filename=filename, mode=mode):
                    prompt = runner.render_prompt(template, mode)
                    before, after = runner.slot_instructions(prompt, {"slot": {"summary_characters": 0}}, mode)
                    self.assertIn("CoT", before)
                    self.assertIn("slot.original_thinking.estimated_tokens", after)
                    self.assertIn("thinking_block", after)
                    self.assertIn("assistant_event", after)
                    self.assertNotRegex(after, r"\d{3}")
                    self.assertEqual('"thinking"' in after, mode == "json_object")

    def test_tokenizer_submission_replaces_plain_and_json_output_instructions(self):
        for template in ["Custom prompt", "要求\n[输出格式]\nJSON", "Task\n{{trajectory}}\n[OUTPUT FORMAT]\nJSON"]:
            prompt = runner.render_prompt(template, "plain", tokenizer_tool=True)
            _, after = runner.slot_instructions(prompt, {"slot": {"summary_characters": 0}}, "plain")
            self.assertIn("count_qwen4_tokens", after)
            self.assertIn("submission_id", after)
            self.assertNotIn("Output plain prose", after)
            self.assertNotIn("JSON", after)

    def test_preview_and_generation_use_the_same_slot_instructions(self):
        env = self.root / "local.env"
        env.write_text("PROVIDER=codex\n")
        cmd = ["--source", "opus55", "--input", str(self.source), "--env", str(env),
               "--output", str(self.args.output)]
        with patch.object(ChatClient, "call", side_effect=self.fake_call) as call:
            run.main(cmd + ["--preview"])
            call.assert_not_called()
            preview = json.loads(next((self.args.output / "previews").glob("*.json")).read_bytes())
            run.main(cmd)
        prompt, blocks = call.call_args_list[0].args
        self.assertEqual(preview["system_prompt"], prompt)
        self.assertEqual(preview["payload"], json.loads(blocks[0]["text"]))
        self.assertEqual(preview["final_instruction"], blocks[-1]["text"])

    def test_dependent_history_resume_and_training_format_are_preserved(self):
        with patch.object(ChatClient, "call", side_effect=self.fake_call), patch.object(runner, "log"):
            target = runner.process_sample(self.ref, self.connection, "prompt", self.args, Event())
            self.assertEqual(len(self.calls), 3)
            self.assertIn("GENERATED_message_2", json.dumps(self.calls[1]))
            second = runner.process_sample(self.ref, self.connection, "prompt", self.args, Event())
            self.assertEqual(len(self.calls), 3, "Resume should call no generation API")
            self.assertEqual(target, second)
        output = json.loads((target / "sample.jsonl").read_text(encoding="utf-8"))
        verify(self.original, output, slots(self.original))
        self.assertEqual(self.source.read_bytes(), self.raw)
        metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        self.assertNotIn("test-secret", json.dumps(metadata))
        self.assertEqual(metadata["usage"]["total_tokens"], 45)
        self.assertEqual(metadata["positions"][0]["original_summary"], "ORIGINAL_SUMMARY")

    def test_failed_task_keeps_only_checkpoints_then_resumes(self):
        def fail_second(prompt, content):
            if len(self.calls) == 1:
                raise CallError("temporary failure")
            return self.fake_call(prompt, content)
        with patch.object(ChatClient, "call", side_effect=fail_second), patch.object(runner, "log"):
            with self.assertRaisesRegex(RuntimeError, "temporary failure"):
                runner.process_sample(self.ref, self.connection, "prompt", self.args, Event())
        self.assertFalse((self.args.output / "tasks").exists())
        self.assertEqual(len(list(self.args.output.rglob("message_2.json"))), 1)
        with patch.object(ChatClient, "call", side_effect=self.fake_call), patch.object(runner, "log"):
            runner.process_sample(self.ref, self.connection, "prompt", self.args, Event())
        self.assertEqual(len(self.calls), 3)

    def test_independent_mode_does_not_include_new_generated_history(self):
        self.args.dependent = False
        with patch.object(ChatClient, "call", side_effect=self.fake_call), patch.object(runner, "log"):
            runner.process_sample(self.ref, self.connection, "prompt", self.args, Event())
        self.assertNotIn("GENERATED_", json.dumps(self.calls[1]))

    def test_source_mutation_prevents_completed_publication(self):
        def mutate(prompt, content):
            result = self.fake_call(prompt, content)
            self.source.write_bytes(b"{}")
            return result
        with patch.object(ChatClient, "call", side_effect=mutate), patch.object(runner, "log"):
            with self.assertRaisesRegex(ValueError, "changed"):
                runner.process_sample(self.ref, self.connection, "prompt", self.args, Event())
        self.assertFalse((self.args.output / "tasks").exists())


class ClientConfigTests(unittest.TestCase):
    def test_config_requires_model_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.env"
            path.write_text("OPENAI_API_KEY=YOUR_API_KEY\nOPENAI_MODEL=YOUR_MODEL\n")
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                ChatClient.from_env(path)

    def test_missing_certificate_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.env"
            path.write_text("OPENAI_API_KEY=test\nOPENAI_MODEL=test\nOPENAI_BASE_URL=https://example.test/v1\n"
                            "OPENAI_CA_BUNDLE=missing.pem\n")
            with self.assertRaises(FileNotFoundError):
                ChatClient.from_env(path)

    def test_unknown_usage_is_not_reported_as_complete(self):
        total = usage_total([{"usage": None}, {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}])
        self.assertIsNone(total["total_tokens"])
        self.assertEqual(total["reported_total_tokens"], 15)


if __name__ == "__main__":
    unittest.main()
