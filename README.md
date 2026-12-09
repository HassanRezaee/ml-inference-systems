# ML Inference Systems

A hands-on CPU inference lab for understanding model-serving trade-offs: dynamic microbatching, admission control, deadlines, exact-response caching, integer quantization, and key/value (KV) cached autoregressive decoding. Built in Python with PyTorch and FastAPI.

**Scope:** a reproducible local engineering experiment, not a production-serving framework or a claim of GPU-scale throughput. It serves a small trained decoder from the companion `llm-post-training-lab`, not a synthetic sleep-based backend. All figures below are generated from the included measured results.

## Results at a glance

**25,800 offered requests, 24 load-test trials, 144 held-out API descriptions, 48 paired decoding measurements.** The reference run used a single CPU inference worker, one PyTorch compute thread, and an in-process HTTPX ASGI transport (no network). Each rate/arm was repeated twice. Every paired arm receives the same request sequence. The workload deliberately favors repeated requests: 80% of draws use 16 hot descriptions; 20% sample all 144.

![Serving throughput and reliability under increasing offered load](reports/reference/serving_envelope.png)

At 600 requests/second, batching increased measured on-time goodput from 249.1 to 597.6 requests/second (a 2.40x increase). At 1,400 requests/second, all uncached arms became overloaded on this host; caching substantially reduced model work for the deliberately hot-key workload.

| Offered rate (req/s) | Configuration | Successful responses | Goodput (req/s) | Mean trial p95 (ms) |
|---:|---|---:|---:|---:|
| 150 | Serial FP32 | 100.0% | 150.4 | 4.06 |
| 150 | Batched FP32 | 100.0% | 150.2 | 5.54 |
| 150 | Batched INT8 | 100.0% | 150.2 | 5.72 |
| 150 | Batched + cache | 100.0% | 150.5 | 5.38 |
| 600 | Serial FP32 | 69.7% | 249.1 | 89.77 |
| 600 | Batched FP32 | 100.0% | 597.6 | 16.30 |
| 600 | Batched INT8 | 100.0% | 574.3 | 23.22 |
| 600 | Batched + cache | 100.0% | 599.4 | 7.09 |
| 1,400 | Serial FP32 | 9.1% | 7.7 | 101.08 |
| 1,400 | Batched FP32 | 16.0% | 25.8 | 99.95 |
| 1,400 | Batched INT8 | 17.7% | 9.7 | 101.06 |
| 1,400 | Batched + cache | 99.0% | 1,305.0 | 33.02 |

Goodput counts successful responses within the 30 ms service-level objective (SLO), divided by elapsed time; successful-response latency excludes rejected and timed-out requests. End-to-end latency includes load-driver scheduling delay. Values are trial means, not pooled percentiles. The large trial-to-trial variability at saturation is visible in the plots; the test does not estimate stable production capacity.

![Tail latency and all-request service-level objective attainment](reports/reference/tail_latency.png)

![Batch formation and overload response outcomes](reports/reference/overload.png)

### Quantization

The identical trained routing checkpoint was evaluated with float32 (FP32) and dynamic INT8 quantization of linear layers. Serialized state size fell from 797.5 KiB to 372.1 KiB (53.3% reduction). Both versions obtained 47.2% accuracy on the 144 held-out descriptions; predicted classes agreed on 141/144 (97.9%). The low absolute task accuracy is disclosed rather than hidden: these checkpoints are compact experimental models, not competitive language models. INT8 did **not** provide a consistent serving-latency improvement in this workload. State-dictionary size is not process memory or accelerator memory.

![Quantization size and held-out prediction agreement](reports/reference/quantization.png)

### Autoregressive decoding

A separate benchmark runs 12 greedy generation steps on real documentation prefixes of lengths 16, 32 and 64 tokens. It compares full-prefix recomputation against incremental causal attention with a KV cache using the same pretrained checkpoint. All 48 paired output token sequences match exactly. At 64 input tokens, mean subsequent-token latency drops from 0.5204 ms to 0.2158 ms (58.5%, or 2.41x faster); first-token latency is similar. These are **engine-only** measurements, not time-to-first-token on a networked streaming service.

![First-token and subsequent-token latency for full-prefix and KV-cached decoding](reports/reference/kv_decoding.png)

Open [the complete standalone HTML report](reports/reference/report.html), [the experimental protocol](docs/methodology.md), or [the recorded trial aggregates](reports/reference/aggregated.json). Request-level results and per-token timings are included so the figures can be independently regenerated.

## Architecture

```mermaid
flowchart TD
    C[Client / open-loop load driver] --> A[FastAPI validation and admission]
    A --> K{Exact-response cache hit?}
    K -->|Yes| R[Return prediction and timing]
    K -->|No| Q[Bounded FIFO queue]
    Q -->|Full| E[HTTP 429]
    Q --> B[Deadline-aware microbatch scheduler]
    B --> W[One background inference worker]
    W --> M[SentencePiece + trained PyTorch decoder]
    M --> P[Eight-label distribution]
    P --> K2[Populate bounded LRU cache if enabled]
    K2 --> R
    B -->|Expired| T[HTTP 504]
    W -->|Backend failure| F[HTTP 503]
    A -.-> O[Health, counters and queue metrics]
    B -.-> O
    W -.-> O
```

- **Microbatching:** collect requests up to a maximum batch size and a short batching window. Right padding is causal-safe; each prediction uses its own last nonpadding position.
- **Admission control:** bounded queue, per-request server deadlines, error mapping, cancellation and drain-on-shutdown. Already-running synchronous kernels cannot be interrupted.
- **Caching:** a bounded least-recently-used exact-text response cache, isolated to the loaded model instance. No semantic similarity or cross-model cache reuse. Disabled by default.
- **Quantization:** real PyTorch dynamic INT8 linear layers; other operations remain floating point. Legacy quantization is intentionally limited to a CPU comparison and the declared PyTorch version range.
- **Incremental decoder:** per-layer key/value tensors and position-aware causal attention, tested against full-prefix logits. Separate from the classification service; this is not continuous batching, paged attention or a streaming-generation server.

## Run locally

Python 3.10+; the measured reference environment was Python 3.13.5, PyTorch 2.10.0+cpu, Linux x86-64. Install PyTorch for your platform if necessary. The quantization experiment requires a supported CPU quantization engine. No API keys, model downloads, or paid infrastructure are needed after dependencies are installed.

```bash
cd ml-inference-systems
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
inference-lab benchmark --config configs/smoke.json --out reports/local-smoke
inference-lab benchmark --config configs/reference.json --out reports/local
```

Open `reports/local/report.html` in a browser. To regenerate figures from the bundled records (without rerunning the benchmark), use:

```bash
inference-lab report --out reports/reference
```

### Serve the model

```bash
inference-lab serve --precision fp32 --max-batch 8 --batch-wait-ms 2 --queue-capacity 64
```

In another terminal:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Compute the discrete Fourier transform.","timeout_ms":100}'
curl http://127.0.0.1:8000/metrics
```

`POST /predict` returns the predicted class, eight probabilities in this order (`fft`, `integrate`, `interpolate`, `linalg`, `ndimage`, `optimize`, `signal`, `stats`), input token count, batch size, cache-hit flag, queue/batch timings, and a model fingerprint. Set `--cache-capacity 64` to enable response caching, or `--precision int8` for quantized CPU inference. The process listens on loopback only. `/docs` provides the generated OpenAPI documentation.

## Measurement definitions

For offered requests with scheduled arrival $a_i$, completion $c_i$, and successful response indicator $s_i$:

$$L_i=c_i-a_i,\qquad G_{\tau}=\frac{\sum_i s_i\mathbf{1}(L_i\leq\tau)}{T},\qquad A_{\tau}=\frac{1}{N}\sum_i s_i\mathbf{1}(L_i\leq\tau).$$

Here $T$ is elapsed wall-clock time and $N$ includes every offered request. $G_{\tau}$ is goodput and $A_{\tau}$ is all-request SLO attainment. Successful-only percentiles are reported alongside rejection and timeout counts so failure cannot improve the apparent latency result by dropping slow requests. Queue metrics are application-level and batch timings are shared across members of a batch.

## Repository layout

```text
assets/                     Trained model checkpoints, tokenizer, public workload, licenses
configs/                    Reference and smoke experiment settings
src/inference_lab/
    model.py                Decoder and incremental KV-cache forward pass
    backend.py              Tokenization, batching, CPU inference and quantization
    scheduler.py            Queue, deadlines, cancellation, caching and metrics
    api.py                  FastAPI routes and response contracts
    benchmark.py            Paired open-loop load and decoder benchmarks
    report.py               Data-driven figures and standalone report
    cli.py                  Serve / benchmark / report entry points
reports/reference/          Raw request records, generation records and figures
tests/                      Real-model and scheduler regression tests
scripts/publish_private.py  Manifest-checked, private-only initial GitHub upload
```

## Limitations and next experiments

The reference experiment is deliberately small and CPU-only. The in-process load driver and application share a host; scheduling overhead and host contention can influence measured capacity. Two short repeats are descriptive, not a confidence interval or SLA guarantee. The workload is cache-friendly, so cache gains cannot be extrapolated to unique prompts. The classifier's low accuracy is a property of the companion research checkpoint. A production deployment would require a suitable model, validation on representative traffic, networked client/server tests, longer repetitions, hardware-specific kernel profiling, authentication, per-tenant isolation and safe cache/privacy policies. GPU serving, continuous batching, paged attention, multi-replica autoscaling, and streaming HTTP generation are not implemented. The Dockerfile and GitHub Actions workflow are included but have not been executed in this environment.

## Sources

Model and workload provenance: [assets/README.md](assets/README.md), [SHA-256 provenance](assets/provenance.json). The real text examples are extracted from public SciPy API documentation; the checkpoints and tokenizer come from the companion `llm-post-training-lab` reference run. No proprietary project data is included.

- [PyTorch dynamic quantization](https://docs.pytorch.org/docs/main/generated/torch.ao.quantization.quantize_dynamic.html) and [quantization migration guidance](https://docs.pytorch.org/docs/main/quantization.html)
- [vLLM benchmarking terminology](https://docs.vllm.ai/en/stable/benchmarking/cli/)
- [FastAPI lifespan events](https://fastapi.tiangolo.com/advanced/events/)

MIT license for original code; upstream notices in `assets/licenses/` apply to the documentation-derived assets.
