# Predicting Layer-Wise Quantization Sensitivity from Weight Statistics in Small Language Models

**Anuvik Thota**

**Research proposal · results pending** | [Completed GPU experiments](../README.md#results) · [Correction history](../docs/measurement-history.md)

## Abstract

Can the distribution of a model’s weights tell us which layers will lose the most precision during quantization? We propose to measure reconstruction error for Llama 3.2 3B and Gemma 2 2B, then test whether a predictor trained on one family transfers to the other. We will compare each predictor against a mean baseline. The cross-family results and the broader quality evaluation remain open.

Separately, we document that a widely-reproduced benchmarking pattern — free-text
generation with first-character answer parsing — produces below-chance MMLU scores that are
easily mistaken for genuine quantization damage. We recommend a baseline-validation gate as
standard practice.

---

## 1. Introduction

A practitioner choosing a quantization format for a 3B model today runs a sweep. That sweep
answers a local question — which config to deploy, on this hardware, for this model — and
its answer does not transfer to the next model. The literature that *does* generalize
(LLM.int8(), GPTQ, AWQ, QLoRA) works by identifying a mechanism: activation outliers,
second-order sensitivity, activation-aware scaling, quantile-matched levels.

This paper takes the mechanistic route for a question practitioners face constantly and
answer by brute force: **which layers will quantization hurt, and can we know before
running an eval?**

The study examines three questions. How well does block-level dynamic range predict reconstruction error? Does the difference between NF4 and FP4 depend on the weight distribution? How much evidence would we need to distinguish downstream accuracy differences?

## 2. Background and related work

**Outliers drive quantization difficulty.** Dettmers et al. (2022) showed that
activation outliers in transformers above ~6.7B parameters break naive INT8, motivating
mixed-precision decomposition (LLM.int8()). Our work applies the analogous question to
*weights* at the block level, and at a scale below where activation outliers dominate.

**Calibration-based methods.** GPTQ (Frantar et al., 2023) uses second-order information
to minimize layerwise output error; AWQ (Lin et al., 2023) protects salient channels
identified from activation statistics. Both establish that per-layer sensitivity varies
and is exploitable. Both require calibration data and a nontrivial optimization. Our
question is whether a large part of that signal is available for free from weights alone.

**NF4 and QLoRA.** Dettmers et al. (2023) introduced NF4, whose levels sit at the
quantiles of a standard normal, reporting that it is information-theoretically optimal for
normally-distributed weights. The premise is explicitly distributional, but the recommendation
is usually applied unconditionally. §4.2 tests the conditional version.

**Where we differ.** The papers above propose *methods*. We propose no method; we test
whether an existing method's damage is *predictable*, and treat that predictability as the
object of study. This is closer in spirit to work on scaling-law-style prediction than to
work on quantization algorithms.

## 3. Corrected benchmark

### 3.1 Setup

Two model families (Llama-3.2-3B-Instruct, Gemma-2-2b-it) × four configurations
(FP16, INT8, FP4, NF4) = 8 variants. Single T4 GPU, 16 GB. Full software versions,
driver, and a stack hash are recorded in `results/environment.json` and attached to every
result row; rows with differing hashes are flagged as non-comparable.

**Naming.** We write FP4 and NF4 rather than "int4" and "int4-nf4". bitsandbytes'
`bnb_4bit_quant_type` defaults to `fp4`, so a config specified without that argument is
FP4 — a distinct format, not a generic 4-bit baseline. This is a documented default that
is easy to misread, and mislabelling it makes the FP4/NF4 comparison unreadable.

**MMLU protocol.** 5-shot, prompts built from the dataset's own `dev` split, scored by
argmax over the logits of the ` A`/` B`/` C`/` D` continuation tokens. No generation, no
string parsing. 40 questions × 8 subjects = 320 per variant, spanning reasoning-heavy,
recall-heavy, and applied categories so task-conditional effects are not averaged away.
All variants see an identical, seeded question set, making comparisons paired.

**Uncertainty.** Accuracy intervals are Wilson score intervals. Pairwise comparisons use
a paired bootstrap (10,000 resamples) and McNemar's exact test, with Holm-Bonferroni
correction across all 28 pairs. With n = 320, the minimum detectable effect at 80% power
is 0.111 — comparisons below that gap are reported as indistinguishable, not as small
effects.

### 3.2 Results

The [verified Colab T4 baseline](../results/t4-llama-baseline/REPORT.md) covers Llama
3.2 3B FP16 and NF4. The full cross-family quality and performance table remains pending.

The [research workflow](../docs/research-workflow.md) describes how to collect the remaining measurements.

### 3.3 Measurement notes

**TTFT and ITL are measured separately.** Prefill is compute-bound and parallel over the
prompt; decode is memory-bandwidth-bound and sequential. Quantization moves them in
different directions, so a single averaged latency number conflates two distinct effects.
We measure TTFT with `max_new_tokens=1` and derive ITL per run from the residual.

**Memory is validated against theory.** Measured weight memory is compared to
`parameters × bits / 8`; a reading outside tolerance raises rather than being recorded.
This is deliberately strict: a 2B FP16 model cannot occupy 24 MB, and a pipeline that
accepts such a reading will publish it.

**Batched throughput and KV cache.** Throughput is reported at batch sizes 1, 4, 16, 32,
with KV-cache memory measured separately from weights. Weight memory alone understates
deployment footprint, and the memory ranking between configs can invert once the cache is
counted, since 4-bit shrinks weights but leaves the FP16 cache untouched.

## 4. Layer sensitivity: measurement and prediction

### 4.1 Hypothesis and method

bitsandbytes quantizes weights in blocks of 64 sharing a single absmax scale. A block
containing one large-magnitude weight has its scale set by that weight, coarsening the
effective grid for the other 63. This yields a directional prediction:

> **H1.** Per-layer reconstruction error increases with the layer's block-level dynamic
> range (mean per-block max/mean |w|).

> **H2.** NF4's advantage over FP4 increases with tail-heaviness.

An earlier implementation used a uniform grid for FP4. Its E2M1 levels are geometrically spaced. That distinction invalidated the original comparison. Both hypotheses await measurements with the corrected codebook.

For every linear layer we compute (a) distribution statistics from FP16 weights —
kurtosis, skewness, outlier ratio, block dynamic range, quantiles — and (b) ground-truth
reconstruction error under blockwise absmax quantization against each format's real level
table — the E2M1 codebook for FP4, the QLoRA table for NF4, and a uniform signed grid for
INT8, which is the only one of the three that genuinely is uniform. We then regress (b) on (a).

**Validation is leave-one-model-family-out.** Training on Llama layers and testing on
Gemma layers answers the question that matters — does this transfer to a model you have
not benchmarked? A random split over layers would leak badly, since layers within one
model are strongly correlated. Every fit is reported against a mean-predictor baseline.

### 4.2 Planned analysis

Report held-out R², mean absolute error and baseline error for each format and model family. Estimate the association between block dynamic range and NF4's relative advantage over FP4. The pipeline writes these measurements to `results/sensitivity_report.json` when run.

### 4.3 Limitation: proxy vs end-task

Reconstruction error is not downstream accuracy. A layer can be reconstructed poorly and
matter little, or well and matter greatly. We measure the proxy because it is cheap and
mechanistically interpretable; establishing the link from layer-level error to end-task
degradation is the primary open item (§8).

## 5. A benchmarking failure mode worth naming

A common pattern — prompt the model, generate a few tokens, read the first character as
the answer — fails silently in a specific way. An instruction model that answers "The
answer is B" is scored as having said "T". Combined with 0-shot prompting, this produced
MMLU accuracies of 0.13–0.37 in an earlier version of this pipeline, for models published
at ~0.60. Below-chance scores (chance = 0.25) were spread across configurations in a
pattern that looked like a quantization-damage gradient.

The failure is not exotic and the fix is not novel; what is worth stating is that nothing
in a typical pipeline objects. We therefore recommend a **baseline-validation gate**: run
the FP16 reference first, compare against the published figure, and abort if the interval
is at or below chance. It costs one model load and catches an entire class of silent
protocol errors. Our implementation is in `eval/harness.py:validate_baseline`.

## 6. Threats to validity

**Hardware and scope.** The completed offline comparison covers Llama FP16 and NF4 on a single Colab T4. The separate L4 experiment measures Qwen streaming. Hardware, model family and serving engine all change between these experiments.

**Transfer.** Two model families provide a limited test of generalization. Calibration-based methods such as AWQ may produce different layer errors from the blockwise formats studied here.

**Statistical power.** At n = 320 per variant, gaps below 0.111 accuracy are unresolvable.
We report such comparisons as indistinguishable rather than as small effects.

**Proxy target.** See §4.3.

## 7. Reproducibility

Follow the [research workflow](../docs/research-workflow.md) to run the benchmark, evaluation and sensitivity stages. The [published results](../results/) include environment records for the completed experiments.

## 8. Next steps

First evaluate the predictor on held-out model families. Further experiments could then address these questions.

1. **Close the proxy gap.** Correlate per-layer reconstruction error with end-task
   degradation under selective per-layer precision — does protecting the top-k predicted
   layers recover accuracy?
2. **Extend to calibration-based methods.** Does the predictor transfer to GPTQ/AWQ error,
   or is the RTN block-scaling mechanism specific?
3. **Widen the family and scale range.** Two families at ~3B is the weakest form of the
   transfer claim; 5+ families across 1B–13B would characterize it.
4. **A second GPU architecture.** One Ampere run would separate architecture-specific INT8
   behaviour from format-intrinsic behaviour.

## References

Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix
Multiplication for Transformers at Scale. *NeurIPS*.

Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient
Finetuning of Quantized LLMs. *NeurIPS*.

Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). GPTQ: Accurate Post-Training
Quantization for Generative Pre-trained Transformers. *ICLR*.

Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., & Steinhardt, J.
(2021). Measuring Massive Multitask Language Understanding. *ICLR*.

Lin, J., Tang, J., Tang, H., Yang, S., Dang, X., & Han, S. (2023). AWQ:
Activation-aware Weight Quantization for LLM Compression and Acceleration. *MLSys*.

Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., & Han, S. (2023). SmoothQuant:
Accurate and Efficient Post-Training Quantization for Large Language Models. *ICML*.
