# Llama and Gemma research workflow

This is the experimental pipeline for comparing eight precision and model combinations. The completed [GPU benchmarks](../README.md#results) have their own [reproduction guide](benchmark-reproduction.md).

## Run on Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ANUVIK2401/modelscope/blob/main/notebooks/modelscope_colab.ipynb)

Before starting the notebook, complete these steps.

1. `Runtime > Change runtime type > T4 GPU`. GPU availability depends on your Colab runtime.
2. Accept the licenses for [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
   and [Gemma-2-2b-it](https://huggingface.co/google/gemma-2-2b-it) — both are gated.
3. Put your [HF token](https://huggingface.co/settings/tokens) in Colab Secrets
   (key icon, left sidebar) as `HF_TOKEN`, and enable notebook access.

Then run §0.4, the **six-minute smoke test**. It pushes one variant through every stage.
If something is misconfigured you find out in six minutes rather than at minute ninety.

Wall-clock figures are planning estimates, not measured in the saved results.

| Stage | Est. wall clock | Resumable |
|---|---|---|
| §0.4 Smoke test — one variant, all stages | ~6 min | — |
| §1 Harness verification — FP16 vs published MMLU | ~4 min | — |
| §2 Benchmarks — throughput, latency, memory ×8 | ~50 min | yes |
| §3 Quality — MMLU, ECE, consistency, perplexity ×8 | ~70 min | yes |
| §4 Significance — paired tests + Holm | <1 min | — |
| §5 Layer sensitivity + predictor | ~8 min, **CPU** | yes |
| §6 Pareto frontier + figures | <1 min | — |
| §7 Save to Drive | ~1 min | — |
| **Total** | **~2h15m** | |

Every stage writes after each variant, so a Colab disconnect costs one variant, not the
run. **Run §7 before closing the tab** — Colab discards the VM disk on disconnect.

## Run locally

```bash
python -m pip install -r requirements.txt

python -m benchmarks.runner        # throughput, latency, memory   (~50 min, resumable)
python -m eval.harness             # MMLU, calibration, perplexity (~70 min, resumable)
python -m analysis.significance    # paired tests + Holm correction
python -m research.run_sensitivity # layer profiling + predictor   (CPU only)
python scripts/build_report.py     # build the research tables
```

The benchmark and evaluation harness require a CUDA GPU with at least 16 GB of memory. The sensitivity stage runs on CPU.

## Research status

The pipeline tests whether FP16 weight statistics predict quantization error on an unseen model family. It fits a predictor on layers from one family and evaluates it on the other. Both the direction of the NF4 advantage over FP4 and the held-out prediction score remain open.

See the [study design](../paper/paper.md), [layer profiler](../research/sensitivity.py), and [predictor](../research/predictor.py). The [correction history](measurement-history.md) explains why the earlier conclusions were withdrawn.
