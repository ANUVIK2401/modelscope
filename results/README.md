# Benchmark evidence

[Watch the demo](https://modelscope-anuvik.vercel.app/) · [Reproduce the experiments](../docs/benchmark-reproduction.md) · [Project overview](../README.md)

## Completed comparisons

| Question | Report | Inspect an input |
| --- | --- | --- |
| How does precision affect streaming? | [Qwen3-8B on L4](l4-qwen-paired/REPORT.md) | Short prompts at concurrency 16, first repeat with [BF16](l4-qwen-paired/bf16/short-c16-r0.json) and [AWQ](l4-qwen-paired/awq/short-c16-r0.json) |
| When does caching help? | [AWQ prefix caching](l4-qwen-prefix/REPORT.md) | Repeated shared prefix with caching [off](l4-qwen-prefix/awq-prefix-False/shared_prefix-c4-r1.json) and [on](l4-qwen-prefix/awq-prefix-True/shared_prefix-c4-r1.json) |
| How much memory does NF4 save? | [Llama 3.2 3B on T4](t4-llama-baseline/REPORT.md) | [Initial run](t4-llama-baseline/initial.csv), [isolated NF4 retry](t4-llama-baseline/isolated-nf4.csv) and [API smoke test](t4-llama-baseline/fastapi-smoke.log) |

In the streaming filenames, `c16` means 16 concurrent requests and `r0` means the first measured block. Each JSON file contains a summary and per-request rows. The cache comparison uses the first pass to warm the cache and the second to measure repeated requests.

## Additional runs

The [extended BF16 run](l4-qwen-bf16-extended/REPORT.md) completed 576 streams before the job timed out during the switch to AWQ. Only condition summaries survived. The [earlier startup failure](l4-qwen-startup-failure/README.md) records a run that served zero requests. The paired analysis uses its own matched samples.
