# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reproduce missing llm_bench latencies being averaged as real durations."""

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "llm_bench"))

from llm_bench_utils.gen_output_data import gen_iterate_data  # noqa: E402
from llm_bench_utils.metrics_print import print_average, print_ldm_unet_vqvae_infer_latency  # noqa: E402
from llm_bench_utils.output_csv import output_avg_min_median  # noqa: E402


def _row(iteration, other_latency, first_latency=5.0):
    data = gen_iterate_data(
        iter_idx=iteration,
        in_size=8,
        infer_count=4,
        out_size=4,
        gen_time=0.2,
        latency=20,
        res_md5="abc",
        prompt_idx=0,
    )
    data["first_token_latency"] = first_latency
    data["other_tokens_avg_latency"] = other_latency
    return data


def main():
    logging.basicConfig(level=logging.INFO, force=True)
    rows = [_row(0, 99.0, 99.0), _row(1, 10.0), _row(2, -1)]
    print_average(rows, [0], batch_size=1, is_text_gen=True)
    summary = output_avg_min_median(rows)[("", 0)]
    print("csv avg/mini/median other latency:", [float(item["other_tokens_avg_latency"]) for item in summary])

    ldm = gen_iterate_data(
        iter_idx=1, in_size=1, infer_count=1, out_size=1, gen_time=0.1, latency=10, res_md5="x", prompt_idx=0
    )
    print_ldm_unet_vqvae_infer_latency(1, ldm, tms=[0.010, 0.004], prompt_idx=0)
    print("stored other unet latency:", ldm["other_tokens_avg_latency"])


if __name__ == "__main__":
    main()
