# R1 findings

Master SHA: `3b7c7c03d4da0b462812ef75b8e55f21d6e9a3b3` (`openvinotoolkit/openvino.genai` master).

Scope was CPU-side Python in `tools/who_what_benchmark`, `tools/llm_bench`, `samples/python`, and `src/python`. Each item below was run on that SHA. Related open reports that were dropped are named in the duplicate-search notes. Issue #5147 (custom `--dataset` support), the text-to-video column-name work in PR #5150, and the visual-text-chat `--dataset` crash were not investigated.

## 1. An OpenVINO IR xml path is resolved two directories too high

- File: `tools/llm_bench/llm_bench_utils/model_utils.py:163` (`resolve_model_dir`). The same `parents[2]` climb is copied at `tools/llm_bench/llm_bench_utils/ov_utils.py:121`, `:938`, `:1053`, `:1441` and `tools/llm_bench/llm_bench_utils/tts_utils.py:125`.
- Confidence: high.

`resolve_model_dir` says it accepts a model directory or an OpenVINO `.xml` and returns the directory that holds the model. The README layout puts `openvino_model.xml` in that directory, next to `config.json`. The code returns `path.parents[2]`.

Repro:

```bash
python3 research/r1/repro_ir_xml_path.py
```

Output:

```text
documented layout: /tmp/r1-ir-model/models/llama-2-7b-chat/openvino_model.xml
resolved: /tmp/r1-ir-model
config beside xml: True
config in resolved dir: False
relative path: tiny/openvino_model.xml
IndexError: 2
```

Expected: `/tmp/r1-ir-model/models/llama-2-7b-chat/openvino_model.xml` resolves to `.../llama-2-7b-chat`, where `config.json` is. `tiny/openvino_model.xml` resolves to `tiny`.

Why it is a bug: `Path.parents[0]` is the directory that contains the file. `parents[2]` is two levels above that. For the documented layout the loader looks for `config.json` in the wrong directory, and that wrong directory often still exists, so the failure is a later "model not found" or a load of the wrong folder. A relative path with only one parent (`tiny/openvino_model.xml`, or a bare `openvino_model.xml`) raises `IndexError` instead of using the xml's directory. This is not a precision subdirectory convention: the function comment and the export layout both put the xml in the model directory.

Proposed fix: return `p.parent` in `resolve_model_dir` and at the five copied checks.

Test idea: build a temp model dir with `config.json` and `openvino_model.xml`, assert `resolve_model_dir(xml) == model_dir`, and assert a relative `tiny/openvino_model.xml` does not raise. A plain directory path stays unchanged.

Duplicate search (open and closed issues and PRs):

- `repo:openvinotoolkit/openvino.genai resolve_model_dir OR parents[2]` (issues: 0, PRs: only the unrelated drafter API and the PR that added the helper, #4240)
- `repo:openvinotoolkit/openvino.genai "model path does not exist"`

No report of this climb.

## 2. FDT norm is not the average share of each answer

- File: `tools/who_what_benchmark/whowhatbench/whowhat_metrics.py:156` through `:168` (`evaluate_divergency`).
- Confidence: high.

The README defines `FDT norm` as the average share of matched tokens before the first divergent token. The best value is 1. The code stores each reference length, replaces that list with its mean, and divides every FDT by that one mean. SDT norm is already the mean of per-answer ratios. FDT norm is not.

Repro:

```bash
python3 research/r1/repro_fdt_norm.py
```

Output:

```text
gold ['Yes Yes Yes Yes', 'No No']
prediction ['Yes Yes Yes Yes', 'Yes Yes']
FDT [4, 0]
FDT norm [1.3333333333333333, 0.0]
aggregate FDT norm 0.6666666666666666
gold ['']
prediction ['Yes']
FDT [0]
FDT norm [nan]
aggregate FDT norm nan
```

The run also prints `RuntimeWarning: invalid value encountered in divide` at `whowhat_metrics.py:160` and `:168`.

Expected: the first pair matches all 4 reference tokens, so its share is 1. The second pair matches none of 2 reference tokens, so its share is 0. The average share is 0.5. An empty reference has no tokens to match. The empty-answer branch already records FDT 0, and SDT norm for two empty answers is 0, so FDT norm should be 0 rather than NaN.

Why it is a bug: a per-answer column must not change when another answer is added to the set. Here both rows are divided by the mean length, `(4 + 2) / 2 = 3`, so a perfect 4-token match is reported as `4/3 = 1.333`. That is above the documented maximum of 1. The aggregate `0.667` is `mean(FDT) / mean(length)`, not the average of the shares `(1 + 0) / 2 = 0.5`. One empty reference makes the whole FDT norm NaN because the mean length is 0.

This is not the ratio-of-means reading of the paper. The README says "average share", SDT norm already averages per-answer ratios, and a share of 1.333 cannot be the intended per-answer value.

Proposed fix: `fdt_norm_i = 0` when the reference length is 0, else `fdt_i / ref_len_i`. The reported FDT norm is the mean of those values.

Test idea: extend `tools/who_what_benchmark/tests/test_unit_divergency.py` with the two-row case above and with an empty reference. The existing single-token SDT cases stay as they are.

Duplicate search:

- `repo:openvinotoolkit/openvino.genai "FDT norm"` finds #5103 and #5316. Both print an FDT norm array, but #5103 is BOS tokens (open PR #5105 and #5083) and #5316 is SDT ignoring tokens that were cut off. Their references have equal length, so the mean-length bug does not show there.
- `repo:openvinotoolkit/openvino.genai evaluate_divergency` also finds closed #4808 / merged #4860 (one-token `tolist()` crash) and open #5042 (same BOS issue as #5103).

None of those describe dividing by the mean reference length.

## 3. A missing latency is averaged as a real duration

- Files: `tools/llm_bench/llm_bench_utils/metrics_print.py:340` and `:386` through `:403`, `tools/llm_bench/llm_bench_utils/output_csv.py:122` through `:130`, `tools/llm_bench/llm_bench_utils/output_json.py:128` through `:137`.
- Confidence: high.

Text generation stores "no other tokens" as `-1`, and the same file prints `-1` as `NA`. Super-resolution stores "no other unet step" as `0` (`metrics_print.py:340`), so the `== -1` NA check does not fire. The console average, the CSV avg/min/median rows, and the JSON `results_averaged` block all add that sentinel into the mean.

Repro:

```bash
python3 research/r1/repro_missing_latency.py
```

Output:

```text
[ INFO ] [Average] P[0] Input token size: 8, 1st token latency: 5.00 ms, 2nd token latency: 4.50 ms/token, 2nd tokens throughput: 222.22 tokens/s
csv avg/mini/median other latency: [4.5, -1.0, 4.5]
[1][P0] First step of unet latency: 10.00 ms, other steps of unet latency: 0.00 ms/step
unet step count: 1
stored other unet latency: 0
```

The measured rows are a warm-up (excluded), one real other-token latency of 10 ms, and one iteration whose other-token latency is the `-1` sentinel. The printed average is `(10 + -1) / 2 = 4.50`, and the throughput is `1000 / 4.50 = 222.22` tokens/s. The only real rate is `1000 / 10 = 100` tokens/s. The CSV minimum is `-1`. With one unet step and one VQVAE step, the log says the other unet steps took `0.00 ms/step` even though `unet step count` is 1.

Expected: the average other-token latency is 10.00 ms/token and the throughput is 100.00 tokens/s. The super-resolution line says `NA` when there is no other unet step, using the same `-1` sentinel as the text path.

Why it is a bug: `-1` is already the missing-value marker (the printer turns it into `NA`). Treating it as a duration makes a run with one real sample and one skipped sample look twice as fast. `0.00 ms/step` is a measurement, not "this step did not run". An average of an empty set is not 0.

Proposed fix: skip `""` and numeric values below 0 when averaging those latency fields in `print_average`, `output_avg_min_median`, and the JSON `results_averaged` loop. In `print_ldm_unet_vqvae_infer_latency`, use `-1` instead of `0` when `len(tms) <= 2`.

Test idea: `tools/llm_bench/tests/test_missing_latency.py` feeds the rows above to the console printer, the CSV summary, and `output_json.write_result`, and checks the one-unet-step log.

Duplicate search:

- `repo:openvinotoolkit/openvino.genai "other_tokens_avg_latency" OR "2nd token latency"`
- `repo:openvinotoolkit/openvino.genai print_ldm_unet OR "other steps of unet"` (PRs: 0)
- Closed #5051 is the batch-size validator, not this average.

No report of the sentinel being included in the mean.

## 4. benchmark_genai.py never rejects an empty prompt

- File: `samples/python/text_generation/benchmark_genai.py:26` through `:31`.
- Confidence: high.

The sample reads the prompt, wraps it in a one-element list, then checks `len(prompt) == 0`. The list length is always 1, including when `-p ""` or an empty `-F` file was given. `samples/python/visual_language_chat/benchmark_vlm.py:107` through `:113` checks the string before any wrapping, so an empty prompt raises `Prompt is empty!` there.

Repro:

```bash
python3 research/r1/repro_empty_prompt.py
```

The script points `PYTHONPATH` at a stand-in `openvino` and `openvino_genai` whose `LLMPipeline` raises if it is constructed. Output:

```text
returncode 1
RuntimeError: pipeline should not be constructed
```

The traceback is in `benchmark_genai.py` at the `LLMPipeline(...)` call, not at the empty-prompt check. `Prompt is empty!` is absent.

Expected: `python benchmark_genai.py -m <model> -p ""` raises `RuntimeError: Prompt is empty!` and does not construct the pipeline. The same applies to an empty prompt file. A non-empty prompt is still passed as a one-element list so `generate()` returns `DecodedResults`.

Why it is a bug: the error string is in the file, and the visual-language sample implements that check on the text. Wrapping first makes the guard dead. An empty prompt proceeds into model load.

Proposed fix: check `len(prompt_text) == 0` before `prompt = [prompt_text]`.

Test idea: run the sample with a fake `openvino_genai` on `PYTHONPATH` and assert stderr contains `Prompt is empty!` and does not construct `LLMPipeline`. Cover both `-p ""` and an empty `-F` file.

Duplicate search:

- `repo:openvinotoolkit/openvino.genai "Prompt is empty"` (issues: only #3937, which is about an empty `<think>` block, not this sample)
- `repo:openvinotoolkit/openvino.genai "Prompt is empty" benchmark_genai` (PRs: #2197, multi-image VLM benchmarking, not this guard)

No report of the dead check.
