"""检查多轮历史、动作边界和长度估计。"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cot.stream import StreamRef, request_for_slot, slots, verify



def patch(events, generated, model):
    output = copy.deepcopy(events)
    path = Path("turn_01.stream.jsonl")
    ref = StreamRef(path.parent, "")
    for slot in slots(output):
        ref.apply({path: output}, {**slot, "turn": path.name}, generated[slot["slot_id"]],
                  model, "simulated_fable52_thinking")
    return output


def message(role, content):
    return {"type": role, "message": {"role": role, "content": content}}


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            {"type": "system", "subtype": "init"},
            message("user", [{"type": "tool_result", "tool_use_id": "old", "content": "observed"}]),
            message("assistant", [{"type": "thinking", "thinking": "", "signature": "original-signature"}]),
            message("assistant", [{"type": "tool_use", "id": "call1", "name": "Bash", "input": {"command": "run"}}]),
            message("user", [{"type": "tool_result", "tool_use_id": "call1", "content": "FUTURE_ERROR"}]),
            message("assistant", [{"type": "thinking", "thinking": "existing source text", "signature": "keep"}]),
        ]
        self.identifier = "line_3_block_0"

    def test_patch_preserves_existing_reasoning_and_all_other_content(self):
        original = copy.deepcopy(self.events)
        output = patch(self.events, {self.identifier: "模拟说明" * 20}, "local-test")
        self.assertEqual(self.events, original)
        self.assertNotIn("signature", output[2]["message"]["content"][0])
        self.assertEqual(output[5], original[5])
        self.assertEqual(verify(original, output)["remaining_empty_blocks"], 0)

    def test_verification_rejects_modified_tool_observation(self):
        output = patch(self.events, {self.identifier: "模拟说明" * 20}, "local-test")
        output[4]["message"]["content"][0]["content"] = "fabricated success"
        with self.assertRaisesRegex(ValueError, "Non-target"):
            verify(self.events, output)

    def test_verification_rejects_stale_signature_or_changed_block_type(self):
        for key, value in [("signature", "stale"), ("type", "text")]:
            output = patch(self.events, {self.identifier: "模拟说明" * 20}, "local-test")
            output[2]["message"]["content"][0][key] = value
            with self.assertRaisesRegex(ValueError, "Unexpected block"):
                verify(self.events, output)

    def test_request_contains_next_action_but_no_future_result(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            source = Path(temporary) / "turn_01.stream.jsonl"
            request, images = request_for_slot(source, self.events, slots(self.events)[0])
        serialized = json.dumps(request)
        self.assertIn("observed", serialized)
        self.assertIn('"command": "run"', serialized)
        self.assertNotIn("FUTURE_ERROR", serialized)
        self.assertEqual(images, [])

    def test_request_provides_observed_images_only(self):
        events = copy.deepcopy(self.events)
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abcd"}}
        events[1]["message"]["content"][0]["content"] = [image]
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            payload, images = request_for_slot(Path(temporary) / "turn_01.stream.jsonl", events, slots(events)[0])
        self.assertEqual(images[0]["block"], image)
        self.assertNotIn('"data": "abcd"', json.dumps(payload))
        self.assertIn("image_reference", json.dumps(payload))

    def test_request_uses_latest_cumulative_thinking_estimate_and_original_runtime(self):
        events = copy.deepcopy(self.events)
        events[0].update({"model": "source-model", "claude_code_version": "original-version",
                          "tools": ["Read", "Bash"], "skills": ["cad"], "cwd": "C:/original"})
        events[2].update({"thinking_duration_ms": 8761, "thinking_display": "updates"})
        events[2]["message"].update({"model": "source-model", "id": "original-message",
                                     "usage": {"output_tokens": 7}})
        updates = [{"type": "system", "subtype": "thinking_tokens", "estimated_tokens": value,
                    "estimated_tokens_delta": delta} for value, delta in [(50, 50), (150, 100), (700, 550)]]
        events[2:2] = updates
        events.append({"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 99999})
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            payload, _ = request_for_slot(Path(temporary) / "turn_01.stream.jsonl", events, slots(events)[0])
        hints = payload["slot"]["original_thinking"]
        self.assertEqual(hints["estimated_tokens"], 700)
        self.assertEqual(hints["token_estimate_source"]["update_count"], 3)
        self.assertEqual(hints["token_estimate_source"]["last_update_source_line"], 5)
        self.assertEqual(hints["token_count_kind"], "stream_estimate")
        self.assertEqual(hints["token_count_scope"], "thinking_block")
        self.assertEqual(hints["thinking_duration_ms"], 8761)
        self.assertEqual(hints["model"], "source-model")
        self.assertEqual(payload["original_runtime_context"]["tools"], ["Read", "Bash"])
        self.assertNotIn("99999", json.dumps(payload))
        self.assertNotIn("FUTURE_ERROR", json.dumps(payload))

    def test_missing_estimate_keeps_duration_without_borrowing_previous_steps_or_final_totals(self):
        events = copy.deepcopy(self.events)
        events.insert(1, {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 2000})
        events[3].update({"thinking_duration_ms": 298, "thinking_display": "updates"})
        events.append({"type": "result", "usage": {"output_tokens_details": {"thinking_tokens": 9000}}})
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            payload, _ = request_for_slot(Path(temporary) / "turn_01.stream.jsonl", events, slots(events)[0])
        hints = payload["slot"]["original_thinking"]
        self.assertIsNone(hints["estimated_tokens"])
        self.assertEqual(hints["thinking_duration_ms"], 298)
        self.assertEqual(hints["token_count_kind"], "unavailable")
        self.assertNotIn("9000", json.dumps(payload))

    def test_shared_estimate_is_labelled_as_event_level_for_multiple_thinking_blocks(self):
        events = copy.deepcopy(self.events)
        events[2]["message"]["content"].append({"type": "thinking", "thinking": ""})
        events.insert(2, {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 500})
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            payload, _ = request_for_slot(Path(temporary) / "turn_01.stream.jsonl", events, slots(events)[0])
        hints = payload["slot"]["original_thinking"]
        self.assertEqual(hints["estimated_tokens"], 500)
        self.assertEqual(hints["token_count_scope"], "assistant_event")
        self.assertEqual(hints["thinking_blocks_in_event"], 2)

    def test_thinking_estimate_from_another_session_is_not_assigned_to_current_block(self):
        events = copy.deepcopy(self.events)
        events[2]["session_id"] = "current"
        events.insert(2, {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 500,
                          "session_id": "other"})
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            payload, _ = request_for_slot(Path(temporary) / "turn_01.stream.jsonl", events, slots(events)[0])
        self.assertIsNone(payload["slot"]["original_thinking"]["estimated_tokens"])

    def test_same_message_parallel_calls_do_not_expose_tool_results(self):
        events = copy.deepcopy(self.events)
        for event in events[2:4]:
            event["message"]["id"] = "same"
        events.insert(5, message("assistant", [{"type": "tool_use", "name": "Read"}]))
        events[5]["message"]["id"] = "same"
        events.insert(3, message("assistant", [{"type": "thinking", "thinking": "FUTURE_SUMMARY"}]))
        events[3]["message"]["id"] = "same"
        events.append(message("assistant", [{"type": "text", "text": "FUTURE_REPLY"}]))
        with tempfile.TemporaryDirectory() as tmp:
            payload, _ = request_for_slot(Path(tmp) / "turn_01.stream.jsonl", events, slots(events)[0])
        self.assertEqual([b["name"] for b in payload["slot"]["next_fixed_assistant_action"]], ["Bash", "Read"])
        self.assertNotIn("FUTURE", json.dumps(payload))
