# Measurement corrections and retractions

[Current results](../README.md#results) · [Reproduction guide](benchmark-reproduction.md)

An audit of the original eight-variant comparison uncovered errors in scoring, memory accounting and statistical analysis. The table traces each error to its effect on the published results and the corresponding fix.

| Defect | Consequence | Fix |
|---|---|---|
| MMLU scored by reading `decoded[0]` of a generated string | "The answer is B" scored as `T`. Accuracy 0.13–0.37 across seven variants, **four of them at or below the 0.25 chance floor**, for models published at ~0.60. (Earlier Colab phase, raw output not in this repo; the published table is in the [README at 1d41faa](https://github.com/ANUVIK2401/modelscope/blob/1d41faa/README.md).) | Logit-based 5-shot scoring over ` A`/` B`/` C`/` D` tokens ([eval/mmlu.py](../eval/mmlu.py)) |
| No baseline validation | Below-chance scores propagated to the README as a quantization-damage gradient | FP16 run is checked against published MMLU and **aborts** on failure ([eval/harness.py](../eval/harness.py)) |
| `ttft_p50_ms = total_time / n_tokens` | Mislabelled: that is mean inter-token latency, algebraically `1000/tokens_per_sec`, so the column carried no information | TTFT and ITL measured separately ([benchmarks/latency.py](../benchmarks/latency.py)) |
| Memory measured via allocator delta under `device_map="auto"` | **24 MB reported for a 2B FP16 model** (the `gemma2-fp16` row); a whole finding was built on it. (Earlier Colab phase, raw output not in this repo; see the [README at 1d41faa](https://github.com/ANUVIK2401/modelscope/blob/1d41faa/README.md).) | Driver-level measurement, asserted against `params × bits / 8` ([models/loader.py](../models/loader.py)) |
| No confidence intervals, n=100 | "0.37 vs 0.35" reported as a finding. The **minimum detectable effect at n=100 is 0.198** — the study needed a 20-point gap and had 2. (The 0.198 is computed by `minimum_detectable_effect(100)` in [analysis/statistics.py](../analysis/statistics.py); the n=100 run is earlier Colab phase, raw output not in this repo.) | Wilson intervals, paired bootstrap, McNemar, Holm–Bonferroni across all 28 pairs ([analysis/statistics.py](../analysis/statistics.py)) |
| `int4` vs `int4_nf4` naming | Read as "4-bit" vs "4-bit, better". bitsandbytes defaults to **fp4**, so these are two different formats — the comparison was unreadable | Variants renamed `fp4` / `nf4` ([models/configs.py](../models/configs.py)) |
| Consistency defined two ways under one column | One version used greedy decoding, making the metric constant 1.0 by construction | Single definition: mean pairwise ROUGE-L under sampling ([eval/consistency.py](../eval/consistency.py)) |
| `except Exception: continue` | Failed variants left no trace; resume logic retried forever, Pareto ran over a silent subset | Failures recorded with `status="failed"` and the error ([benchmarks/runner.py](../benchmarks/runner.py)) |
| Two parallel implementations, one written as string literals from a notebook cell | Every published number came from the **untested** path | One implementation, imported everywhere; 113 tests in CI |
| `recommend.py` read a `relevance_score` column | Nothing ever produced it — raised on real data | Column removed; quality floor now relative to FP16 baseline |
| FP4 modelled as a uniform 15-level grid | FP4 is **E2M1** — floating point, geometrically spaced. The stand-in flattered FP4 on flat distributions and **flipped the sign of H2**, the study's own headline hypothesis | Real E2M1 codebook derived from the bit fields ([research/sensitivity.py](../research/sensitivity.py)); H2 re-opened pending a committed run |
| Batch sizes `[1,4,16,32]` declared but unused | Every throughput number was batch 1, the least deployment-relevant setting | Batched throughput + KV-cache memory measured ([benchmarks/throughput.py](../benchmarks/throughput.py)) |
| Per-question flags written to a fixed path regardless of target CSV | A smoke-test run would merge its flags into the shared file that `significance.py` reads, seeding paired McNemar tests with rows of different provenance | Flags file derived from `csv_path` ([eval/harness.py](../eval/harness.py)) |

**Findings retracted.** The previous README's *"NF4 is worse than plain INT4"*, *"Gemma is
faster per MB"*, *"INT4 strictly beats INT8"*, and this project's own **H2** all rested on
the defects above.

H2 is the sharpest case: the hypothesis was confirmed by a reference implementation that
modelled FP4 as something FP4 is not, so that confirmation is void. The first
two claims are unsupported. The third is likely a T4-specific artifact of the LLM.int8()
path on hardware without wide INT8 tensor cores, and is not claimed to generalize.
