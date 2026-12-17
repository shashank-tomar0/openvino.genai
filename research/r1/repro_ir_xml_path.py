# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reproduce llm_bench resolve_model_dir climbing past the model directory."""

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "llm_bench"))


def _stub(name, **attrs):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        sys.modules[name] = module
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


_stub("librosa")
_stub("soundfile")
_stub("llm_bench_utils.config_class", PA_ATTENTION_BACKEND="PA")

from llm_bench_utils.model_utils import resolve_model_dir  # noqa: E402


def main():
    model_dir = Path("/tmp/r1-ir-model/models/llama-2-7b-chat")
    model_dir.mkdir(parents=True, exist_ok=True)
    xml_path = model_dir / "openvino_model.xml"
    xml_path.write_text("<net/>", encoding="utf-8")
    (model_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")

    shallow = Path("tiny/openvino_model.xml")
    print("documented layout:", xml_path)
    print("resolved:", resolve_model_dir(xml_path))
    print("config beside xml:", (xml_path.parent / "config.json").is_file())
    print("config in resolved dir:", (resolve_model_dir(xml_path) / "config.json").is_file())
    print("relative path:", shallow)
    try:
        print("resolved:", resolve_model_dir(shallow))
    except Exception as error:
        print(type(error).__name__ + ":", error)


if __name__ == "__main__":
    main()
