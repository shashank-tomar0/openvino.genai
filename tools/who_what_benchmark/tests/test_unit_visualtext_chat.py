# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import transformers.image_utils as image_utils

from whowhatbench.chat_visualtext_evaluator import ChatVisualTextEvaluator
from whowhatbench.wwb import load_prompts


class _Config:
    model_type = "unit-test"


class _Model:
    config = _Config()


def _args(dataset, model_type="visual-text-chat", split=None, dataset_field="text"):
    return SimpleNamespace(
        dataset=dataset,
        model_type=model_type,
        split=split,
        dataset_field=dataset_field,
    )


def _run(monkeypatch, tmp_path, test_data):
    # Same stand-in TextEvaluator uses, so __init__ does not download a model.
    monkeypatch.setattr("whowhatbench.chat_visualtext_evaluator.TextSimilarity", lambda _: None)
    seen = []

    def gen_answer_fn(model, inputs, *args, **kwargs):
        seen.append(inputs)
        return ["answer"]

    ChatVisualTextEvaluator(
        base_model=_Model(),
        gt_data=str(tmp_path / "gt.csv"),
        test_data=test_data,
        gen_answer_fn=gen_answer_fn,
    )
    return seen


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_conversation_file_reaches_evaluator(monkeypatch, tmp_path, suffix):
    monkeypatch.setattr(image_utils, "load_image", lambda path: f"img:{Path(path).name}")
    conversation = [
        {"text": "What animal is this?", "images": ["cat.jpg", "dog.jpg"]},
        {"text": "What color are the cabinets?", "images": []},
    ]
    path = tmp_path / f"chats{suffix}"
    if suffix == ".json":
        path.write_text(json.dumps([conversation]), encoding="utf-8")
    else:
        path.write_text(json.dumps(conversation) + "\n", encoding="utf-8")

    loaded = load_prompts(_args(str(path)))
    seen = _run(monkeypatch, tmp_path, loaded)

    assert len(seen) == 1
    assert seen[0] == [
        {"prompt": "What animal is this?", "images": ["img:cat.jpg", "img:dog.jpg"], "videos": None},
        {"prompt": "What color are the cabinets?", "images": None, "videos": None},
    ]


def test_string_images_value_is_one_image(monkeypatch, tmp_path):
    monkeypatch.setattr(image_utils, "load_image", lambda path: f"img:{Path(path).name}")
    conversation = [[{"text": "What animal is this?", "images": "cat.jpg"}]]
    path = tmp_path / "chats.json"
    path.write_text(json.dumps(conversation), encoding="utf-8")

    loaded = load_prompts(_args(str(path)))
    seen = _run(monkeypatch, tmp_path, loaded)

    assert seen == [
        [{"prompt": "What animal is this?", "images": ["img:cat.jpg"], "videos": None}],
    ]


def test_csv_row_reaches_evaluator(monkeypatch, tmp_path):
    image = object()
    monkeypatch.setattr(image_utils, "load_image", lambda path: image)
    csv_path = tmp_path / "chats.csv"
    csv_path.write_text("prompts,images\nWhat animal is this?,cat.jpg\n", encoding="utf-8")

    loaded = load_prompts(_args(str(csv_path)))
    seen = _run(monkeypatch, tmp_path, loaded)

    assert seen == [
        [{"prompt": "What animal is this?", "images": [image], "videos": None}],
    ]


def test_missing_test_data_uses_prepare_default_data(monkeypatch, tmp_path):
    monkeypatch.setattr("whowhatbench.chat_visualtext_evaluator.TextSimilarity", lambda _: None)
    builtin = [[{"prompt": "built-in", "images": None, "videos": None}]]
    calls = []

    def fake_prepare(self, custom_path=None):
        calls.append(custom_path)
        return builtin

    monkeypatch.setattr(ChatVisualTextEvaluator, "prepare_default_data", fake_prepare)
    seen = []

    def gen_answer_fn(model, inputs, *args, **kwargs):
        seen.append(inputs)
        return ["answer"]

    ChatVisualTextEvaluator(
        base_model=_Model(),
        gt_data=str(tmp_path / "gt.csv"),
        test_data=None,
        gen_answer_fn=gen_answer_fn,
    )

    assert calls == [None]
    assert seen == builtin


def test_hub_keeps_image_column_with_turn_list(monkeypatch, tmp_path):
    image_a = object()
    image_b = object()
    turns = [
        {"text": "What animal is this?", "images": []},
        {"text": "What color are the cabinets?", "images": []},
    ]

    class _Data:
        column_names = ["text", "images"]

        def __getitem__(self, key):
            if key == "text":
                return [turns]
            if key == "images":
                return [[image_a, image_b]]
            raise KeyError(key)

    monkeypatch.setattr("whowhatbench.wwb.load_dataset", lambda **kwargs: _Data())
    loaded = load_prompts(_args("org/vlm-chat", split="validation"))

    assert isinstance(loaded["prompts"][0], list)
    assert loaded["images"] == [[image_a, image_b]]

    seen = _run(monkeypatch, tmp_path, loaded)

    assert len(seen) == 1
    assert seen[0][0]["prompt"] == "What animal is this?"
    assert seen[0][0]["images"] == [image_a, image_b]
    assert seen[0][1]["prompt"] == "What color are the cabinets?"
    assert seen[0][1]["images"] is None
    assert all(turn["videos"] is None for turn in seen[0])


def test_string_turns_stay_one_conversation(monkeypatch, tmp_path):
    seen = _run(
        monkeypatch,
        tmp_path,
        {"prompts": [["What animal is this?", "What color are the cabinets?"]]},
    )

    assert seen == [
        [
            {"prompt": "What animal is this?", "images": None, "videos": None},
            {"prompt": "What color are the cabinets?", "images": None, "videos": None},
        ]
    ]


def test_turn_list_without_image_column_keeps_its_images(monkeypatch, tmp_path):
    seen = _run(
        monkeypatch,
        tmp_path,
        {
            "prompts": [
                [
                    {"text": "What animal is this?", "images": ["cat", "dog"]},
                    {"text": "What color are the cabinets?", "images": []},
                ]
            ]
        },
    )

    assert seen == [
        [
            {"prompt": "What animal is this?", "images": ["cat", "dog"], "videos": None},
            {"prompt": "What color are the cabinets?", "images": None, "videos": None},
        ]
    ]


def test_shorter_image_list_is_not_truncated(monkeypatch, tmp_path):
    image = object()
    seen = _run(monkeypatch, tmp_path, {"prompts": ["one", "two"], "images": [image]})

    assert [chat[0]["prompt"] for chat in seen] == ["one", "two"]
    assert seen[0][0]["images"] == [image]
    assert seen[1][0]["images"] is None
    assert seen[0][0]["videos"] is None and seen[1][0]["videos"] is None


def test_cli_dataset_is_passed_to_visual_text_chat(monkeypatch, tmp_path):
    import whowhatbench.wwb as wwb

    image = object()
    csv_path = tmp_path / "chats.csv"
    csv_path.write_text("prompts,images\nWhat animal is this?,cat.jpg\n", encoding="utf-8")
    monkeypatch.setattr(image_utils, "load_image", lambda path: image)

    captured = {}

    class _Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(wwb.EVALUATOR_REGISTRY, "visual-text-chat", _Recorder)
    processor = SimpleNamespace(chat_template="template", tokenizer=SimpleNamespace(chat_template="template"))
    monkeypatch.setattr(wwb, "load_processor", lambda args: (processor, SimpleNamespace(model_type="llava")))

    args = SimpleNamespace(
        model_type="visual-text-chat",
        base_model="org/model",
        target_model=None,
        hf=True,
        genai=False,
        gt_data=str(tmp_path / "gt.csv"),
        dataset=str(csv_path),
        num_samples=1,
        data_encoder="encoder",
        max_new_tokens=8,
        pruning_ratio=None,
        relevance_weight=None,
        device="CPU",
        generation_config_extra=None,
    )

    wwb.create_evaluator(object(), args)

    assert captured["test_data"]["prompts"] == ["What animal is this?"]
    assert captured["test_data"]["images"] == [image]
    assert captured["test_data"]["videos"] == [None]
