from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import tempfile
import unittest

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "agent"))

import multimodal_conversable_agent  # noqa: F401,E402
import autogen.oai.gemini as gemini  # noqa: E402
from google.ai.generativelanguage import Content, Part  # noqa: E402


def _part_kind(part):
    return part._pb.WhichOneof("data")


def _image_block(path):
    return {
        "type": "image_url",
        "image_url": {"url": str(path)},
    }


def _run_fake_gemini(messages):
    captured = {}

    class FakeChat:
        def __init__(self, history):
            self.history = list(history)

        def send_message(self, parts, stream=False, **kwargs):
            sent_parts = list(parts)
            captured["sent_parts"] = sent_parts
            captured["stream"] = stream
            self.history.append(Content(role="user", parts=sent_parts))
            self.history.append(
                Content(
                    role="model",
                    parts=[Part(text="ANSWER: (C)\nTERMINATE")],
                )
            )

    class FakeModel:
        def __init__(self, model_name, **kwargs):
            captured["model_name"] = model_name

        def start_chat(self, history, **kwargs):
            captured["history"] = list(history)
            return FakeChat(history)

        def count_tokens(self, value):
            return SimpleNamespace(total_tokens=7)

    with patch.object(gemini.genai, "GenerativeModel", FakeModel), patch.object(
        gemini.genai, "configure", lambda **kwargs: None
    ):
        client = gemini.GeminiClient(api_key="test-key")
        response = client.create(
            {
                "model": "gemini-3.1-pro-preview",
                "messages": messages,
            }
        )

    captured["response"] = response
    return captured


class GeminiMultimodalRequestTest(unittest.TestCase):
    def test_initial_request_sends_task_text_and_both_images(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            image_paths = []
            for index, color in enumerate(("red", "blue"), start=1):
                path = temp_path / f"image_{index}.png"
                Image.new("RGB", (8, 8), color=color).save(path)
                image_paths.append(path)

            captured = _run_fake_gemini(
                [
                    {
                        "role": "system",
                        "content": [
                            {"type": "text", "text": "SYSTEM INSTRUCTIONS\n"}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "TOOL: generate_image_with_selection\n"
                                    "QUESTION: Which direction?\n"
                                    "OPTIONS: A, B, C, D"
                                ),
                            },
                            _image_block(image_paths[0]),
                            _image_block(image_paths[1]),
                        ],
                    },
                ]
            )

        # With the pinned pyautogen 0.2.35 (as in the paper runs) the system
        # message and the task text are sent as two separate text parts.
        sent_parts = captured["sent_parts"]
        self.assertEqual(
            [_part_kind(part) for part in sent_parts],
            ["text", "text", "inline_data", "inline_data"],
        )
        self.assertIn("SYSTEM INSTRUCTIONS", sent_parts[0].text)
        self.assertIn("TOOL: generate_image_with_selection", sent_parts[1].text)
        self.assertIn("QUESTION: Which direction?", sent_parts[1].text)
        self.assertIn("OPTIONS: A, B, C, D", sent_parts[1].text)
        self.assertEqual(
            captured["response"].choices[0].message.content,
            "ANSWER: (C)\nTERMINATE",
        )

    def test_followup_sends_generated_observation_image(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_path = temp_path / "input.png"
            generated_path = temp_path / "generated.png"
            Image.new("RGB", (8, 8), color="red").save(input_path)
            Image.new("RGB", (8, 8), color="green").save(generated_path)

            captured = _run_fake_gemini(
                [
                    {
                        "role": "system",
                        "content": [
                            {"type": "text", "text": "SYSTEM INSTRUCTIONS\n"}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "TASK QUESTION"},
                            _image_block(input_path),
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": "ACTION: call generate_image_with_selection",
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "OBSERVATION: Execution success.",
                            },
                            _image_block(generated_path),
                        ],
                    },
                ]
            )

        self.assertEqual(len(captured["history"]), 2)
        initial_parts = captured["history"][0].parts
        self.assertEqual(
            [_part_kind(part) for part in initial_parts],
            ["text", "text", "inline_data"],
        )
        self.assertIn("SYSTEM INSTRUCTIONS", initial_parts[0].text)
        self.assertIn("TASK QUESTION", initial_parts[1].text)

        sent_parts = captured["sent_parts"]
        self.assertEqual(
            [_part_kind(part) for part in sent_parts],
            ["text", "inline_data"],
        )
        self.assertEqual(
            sent_parts[0].text,
            "OBSERVATION: Execution success.",
        )


if __name__ == "__main__":
    unittest.main()
