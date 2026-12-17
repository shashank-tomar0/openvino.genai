# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import sys
from pathlib import Path

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

from llm_bench_utils.gen_output_data import gen_iterate_data  # noqa: E402
from llm_bench_utils.metrics_print import print_average, print_ldm_unet_vqvae_infer_latency  # noqa: E402
from llm_bench_utils.output_csv import output_avg_min_median  # noqa: E402
from llm_bench_utils.output_json import write_result  # noqa: E402


def _row(iteration, other_latency, first_latency=5.0, prompt_idx=0):
    data = gen_iterate_data(
        iter_idx=iteration,
        in_size=8,
        infer_count=4,
        out_size=4,
        gen_time=0.2,
        latency=20,
        res_md5="abc",
        prompt_idx=prompt_idx,
    )
    data["first_token_latency"] = first_latency
    data["other_tokens_avg_latency"] = other_latency
    data["first_token_infer_latency"] = first_latency
    data["other_tokens_infer_avg_latency"] = other_latency
    return data


def _measured_rows():
    # Iteration 0 is the warm-up. Iteration 2 has no other tokens, stored as -1.
    return [_row(0, 99.0, first_latency=99.0), _row(1, 10.0), _row(2, -1)]


def test_print_average_ignores_unset_other_token_latency(caplog):
    with caplog.at_level(logging.INFO):
        print_average(_measured_rows(), [0], batch_size=1, is_text_gen=True)
    assert "2nd token latency: 10.00 ms/token" in caplog.text
    assert "2nd tokens throughput: 100.00 tokens/s" in caplog.text


def test_csv_average_ignores_unset_other_token_latency():
    grouped = output_avg_min_median(_measured_rows())
    summary = grouped[("", 0)]
    assert float(summary[0]["other_tokens_avg_latency"]) == pytest.approx(10.0)
    assert float(summary[1]["other_tokens_avg_latency"]) == pytest.approx(10.0)
    assert float(summary[2]["other_tokens_avg_latency"]) == pytest.approx(10.0)


def test_json_average_ignores_unset_other_token_latency(tmp_path):
    report = tmp_path / "report.json"
    write_result(
        report,
        "tiny",
        "ov",
        "CPU",
        {"num_beams": 1, "batch_size": 1},
        _measured_rows(),
        0.1,
        "FP16",
        {},
        None,
    )
    averaged = json.loads(report.read_text(encoding="utf-8"))["perfdata"]["results_averaged"]
    assert averaged["second_avg_latency"] == pytest.approx(10.0)
    assert averaged["second_token_throughput"] == pytest.approx(100.0)


def test_ldm_other_step_latency_is_unset_when_only_one_unet_step_ran(caplog):
    row = gen_iterate_data(
        iter_idx=1, in_size=1, infer_count=1, out_size=1, gen_time=0.1, latency=10, res_md5="x", prompt_idx=0
    )
    with caplog.at_level(logging.INFO):
        print_ldm_unet_vqvae_infer_latency(1, row, tms=[0.010, 0.004], prompt_idx=0)
    assert row["other_tokens_avg_latency"] == -1
    assert "other steps of unet latency: NA" in caplog.text
