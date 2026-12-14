# ModelScope

**How long does a user wait for the first word of an LLM response?** I built ModelScope to measure how model precision, concurrent requests and repeated prompts affect that wait on a single GPU.

[**Watch the 99-second demo**](https://modelscope-anuvik.vercel.app/) · [Results](#results) · [Rebuild the reports](#rebuild-the-reports) · [Run on a GPU](docs/benchmark-reproduction.md) · [Colab notebook](https://colab.research.google.com/github/ANUVIK2401/modelscope/blob/main/notebooks/modelscope_colab.ipynb)

[![Play the ModelScope demo by Anuvik Thota, 1 minute 39 seconds](docs/demo/poster.jpg)](https://modelscope-anuvik.vercel.app/)

[![CI](https://github.com/ANUVIK2401/modelscope/actions/workflows/ci.yml/badge.svg)](https://github.com/ANUVIK2401/modelscope/actions/workflows/ci.yml) · [Python tests](tests/) · [MIT license](LICENSE)

## Results

On a single NVIDIA L4, **4-bit AWQ more than doubled the rate of on-time replies** for short prompts. With long prompts, the configuration that handled the most on-time requests still missed the latency target for some users.

| Experiment | Measured outcome | Evidence |
| --- | --- | --- |
| Qwen3-8B on Cloud Run L4, 16 concurrent short prompts | Switching from BF16 to AWQ raised goodput from **3.55 to 7.74 requests/s**. The 95th percentile wait fell from 279 to 195 ms. | [Paired report](results/l4-qwen-paired/REPORT.md) |
| Qwen3-8B AWQ on L4, four concurrent requests sharing a prefix | On the warm repeat, caching cut the 95th percentile wait from **1,217 to 67 ms**. A first pass over distinct prefixes stayed near 1.1 requests/s either way. | [Cache on vs. off](results/l4-qwen-prefix/REPORT.md) |
| Llama 3.2 3B on Colab T4, offline generation | NF4 used **49.5% less GPU memory** after loading. FP16 generated more tokens per second at all four tested batch sizes. | [T4 report](results/t4-llama-baseline/REPORT.md) |

**Goodput** counts successful requests per second whose first token arrived within the target. The target was 500 ms for short prompts and 1,500 ms for long prompts. **p95** is the wait at the 95th percentile.

### Choosing a concurrency limit

For long prompts, AWQ handled 0.98 on-time requests/s at concurrency four, but p95 reached 1,759 ms. With a strict 1,500 ms p95 budget, concurrency one was the best tested option at 471 ms and 0.45 on-time requests/s.

![Short and long prompt latency on the L4. At four concurrent long prompts both variants exceed the 1,500 ms target.](results/l4-qwen-paired/ttft-by-concurrency.png)

All 384 timed streams in the paired run completed successfully. A separate check used 40 synthetic arithmetic and fact-extraction prompts. The T4 comparison used one successful offline run per format. Each result applies to its own workload and hardware. [Measurement protocol](docs/benchmark-reproduction.md) · [Raw samples](results/l4-qwen-paired/) · [Extended BF16 run](results/l4-qwen-bf16-extended/REPORT.md) · [Earlier startup failure](results/l4-qwen-startup-failure/)

## What I built

- **Streaming benchmark.** A Python client sends matched requests to vLLM, records the first nonempty content in each HTTP stream and checks completion and token usage. [Benchmark client](benchmarks/qwen_serving.py) · [Cloud Run launcher](scripts/run_qwen_cloud.sh)
- **Inference service.** FastAPI exposes health, generation and Prometheus metrics. The T4 smoke test loaded Llama NF4 and exercised both health and generation. [API](serve/api.py) · [Metrics](serve/metrics.py) · [Smoke log](results/t4-llama-baseline/fastapi-smoke.log)
- **Evaluation and reporting.** The offline pipeline validates memory readings and the FP16 baseline, scores multiple-choice answers from logits and records failed variants for inspection. [Loader](models/loader.py) · [Evaluation](eval/) · [Statistics](analysis/statistics.py) · [Measurement corrections](docs/measurement-history.md)

## Rebuild the reports

Use Python 3.11 or newer on a CPU. From a fresh checkout, these commands regenerate the tables and latency chart from saved samples. They write to the existing result directories.

```bash
git clone https://github.com/ANUVIK2401/modelscope.git
cd modelscope
python3 -m venv .venv
source .venv/bin/activate
python -m pip install httpx matplotlib
python -m scripts.report_qwen_serving results/l4-qwen-paired
python -m scripts.report_qwen_serving results/l4-qwen-prefix --prefix
python scripts/report_llama_baseline.py
```

Open the [paired report](results/l4-qwen-paired/REPORT.md) to see the per-condition counts, repeat ranges and exact-match comparison. To collect fresh samples, follow the [GPU reproduction guide](docs/benchmark-reproduction.md).

## Repository guide

| Goal | Start here |
| --- | --- |
| Inspect measurements and environment records | [Results](results/) · [Report scripts](scripts/) |
| Run workloads or serve a model | [Benchmarks](benchmarks/) · [Model configurations](models/) · [FastAPI service](serve/) |
| Evaluate quality and compare variants | [Evaluation](eval/) · [Statistical analysis](analysis/) |
| Explore the proposed layer-sensitivity study | [Research workflow](docs/research-workflow.md) · [Predictor](research/) · [Research proposal](paper/paper.md) |
| Verify or contribute | [Tests](tests/) · [CI](.github/workflows/ci.yml) · [Contributing](CONTRIBUTING.md) |

The broader Llama and Gemma quality sweep and cross-family prediction results are still pending. The [measurement history](docs/measurement-history.md) explains which earlier conclusions were withdrawn and why.

Built by [Anuvik Thota](https://github.com/ANUVIK2401).
