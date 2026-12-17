# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reproduce benchmark_genai.py accepting an empty prompt."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "samples" / "python" / "text_generation" / "benchmark_genai.py"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "fakepkgs"
        genai = fake / "openvino_genai"
        genai.mkdir(parents=True)
        (genai / "__init__.py").write_text(
            "class LLMPipeline:\n"
            "    def __init__(self, *args, **kwargs):\n"
            "        raise RuntimeError('pipeline should not be constructed')\n"
            "class GenerationConfig:\n"
            "    pass\n"
            "class SchedulerConfig:\n"
            "    pass\n"
            "__version__ = 'test'\n",
            encoding="utf-8",
        )
        ov = fake / "openvino"
        ov.mkdir()
        (ov / "__init__.py").write_text("def get_version():\n    return 'test'\n", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(fake) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, str(SAMPLE), "-m", "unused-model", "-p", ""],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        print("returncode", result.returncode)
        print(result.stderr)


if __name__ == "__main__":
    main()
