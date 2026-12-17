# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reproduce FDT norm using the mean reference length instead of each answer's share."""

import sys
import types
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = ROOT / "tools" / "who_what_benchmark"
sys.path.insert(0, str(PKG_ROOT))

if "whowhatbench" not in sys.modules:
    package = types.ModuleType("whowhatbench")
    package.__path__ = [str(PKG_ROOT / "whowhatbench")]
    package.__package__ = "whowhatbench"
    sys.modules["whowhatbench"] = package


def _stub(name, **attrs):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        sys.modules[name] = module
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


_stub("cv2")
_stub("tqdm", tqdm=lambda iterable, **kwargs: iterable)
_stub("sentence_transformers", SentenceTransformer=object, util=object())
_stub("skimage")
_stub("skimage.metrics", structural_similarity=None)
_stub("sklearn")
_stub("sklearn.metrics")
_stub("sklearn.metrics.pairwise", cosine_similarity=None)
_stub("PIL", Image=object)
_stub("transformers", AutoTokenizer=object, CLIPImageProcessor=object, CLIPModel=object)

from whowhatbench.whowhat_metrics import evaluate_divergency  # noqa: E402

_VOCAB = {"Yes": 1, "No": 2}


class _WordTokenizer:
    def encode(self, text, return_tensors=None):
        ids = [_VOCAB[word] for word in text.split()]
        return torch.tensor([ids], dtype=torch.long)


def _show(gold, prediction):
    metric, per_question = evaluate_divergency(
        _WordTokenizer(),
        pd.DataFrame({"answers": gold}),
        pd.DataFrame({"answers": prediction}),
    )
    print("gold", gold)
    print("prediction", prediction)
    print("FDT", list(per_question["FDT"]))
    print("FDT norm", [float(value) for value in per_question["FDT norm"]])
    print("aggregate FDT norm", float(metric["FDT norm"]))


def main():
    _show(["Yes Yes Yes Yes", "No No"], ["Yes Yes Yes Yes", "Yes Yes"])
    _show([""], ["Yes"])


if __name__ == "__main__":
    main()
