"""Open-loop application-level load testing and isolated decoder microbenchmarks."""
from __future__ import annotations
import asyncio
import csv
import json
import platform
import random
from pathlib import Path
from time import perf_counter
from dataclasses import dataclass, asdict

import httpx
import numpy as np
import torch
from .api import create_app
from .backend import Router
from .model import load_decoder
from .scheduler import Scheduler, Settings

@dataclass(frozen=True)
class Arm:
    name: str
    precision: str
    max_batch: int
    batch_wait_ms: float
    cache_capacity: int = 0

ARMS = (Arm("serial_fp32", "fp32", 1, 0), Arm("batch_fp32", "fp32", 8, 2),
        Arm("batch_int8", "int8", 8, 2), Arm("batch_cache", "fp32", 8, 2, 64))

def rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def workload(source, n, seed, hot_fraction=.8):
    """Same request sequence for every arm within a rate/repeat pair."""
    rng = random.Random(seed)
    hot = rng.sample(source, min(16, len(source)))
    return [rng.choice(hot if rng.random() < hot_fraction else source) for _ in range(n)]

def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else None

def summarize(records, elapsed, metrics, slo_ms):
    ok = [r for r in records if r["status"] == 200]
    lat = [r["latency_ms"] for r in ok]
    ontime = sum(r["latency_ms"] <= slo_ms for r in ok)
    cached = sum(bool(r["cached"]) for r in ok)
    return {"requests": len(records), "successes": len(ok),
            "rejected": sum(r["status"] == 429 for r in records),
            "timeouts": sum(r["status"] == 504 for r in records),
            "other_errors": sum(r["status"] not in (200,429,504) for r in records),
            "elapsed_s": elapsed, "success_fraction": len(ok)/len(records),
            "throughput_rps": len(ok)/elapsed, "goodput_rps": ontime/elapsed,
            "slo_fraction_all": ontime/len(records),
            "p50_ms": pct(lat,50), "p95_ms": pct(lat,95), "p99_ms": pct(lat,99),
            "dispatch_lag_p95_ms": pct([r["dispatch_lag_ms"] for r in records],95),
            "queue_p95_ms": pct([r["queue_ms"] for r in ok if not r["cached"]],95),
            "cache_hit_fraction": cached/len(ok) if ok else 0.,
            "mean_batch": metrics["model_items"]/metrics["batches"] if metrics["batches"] else 0.,
            "model_items":metrics["model_items"],"batches":metrics["batches"],
            "queue_peak":metrics["queue_peak"], "slo_ms":slo_ms,
            "label_accuracy_successes": sum(r["predicted"] == r["label"] for r in ok)/len(ok) if ok else None}

async def load_trial(backend, arm, source, rate, repeat, duration, slo_ms, deadline_ms):
    scheduler = Scheduler(backend, Settings(arm.max_batch, arm.batch_wait_ms, 64, arm.cache_capacity))
    app = create_app(scheduler, backend.identity)
    n = max(1, round(rate * duration))
    inputs = workload(source, n, 2026 + repeat * 1000 + rate)
    # Warm kernels before timing; do not prepopulate the response cache.
    await asyncio.to_thread(backend.predict, [r["text"] for r in source[:16]])
    records = []
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://inference") as client:
            t0 = perf_counter()
            async def send(i, item):
                scheduled = t0 + i/rate
                sent = perf_counter()
                response = await client.post("/predict", json={"text":item["text"], "timeout_ms":deadline_ms})
                done = perf_counter()
                body = response.json() if response.status_code == 200 else {}
                pred = body.get("prediction", {})
                records.append({"arm":arm.name,"rate":rate,"repeat":repeat,"request":i,"id":item["id"],
                    "label":item["label"],"status":response.status_code,
                    "latency_ms":(done-scheduled)*1000,"service_ms":(done-sent)*1000,
                    "dispatch_lag_ms":max(0.,(sent-scheduled)*1000),"cached":body.get("cached",False),
                    "batch_size":body.get("batch_size",0),"queue_ms":body.get("queue_ms",0.),
                    "batch_ms":body.get("batch_ms",0.),"predicted":pred.get("label",""),
                    "input_tokens":pred.get("input_tokens",0)})
            tasks = []
            # Open-loop: scheduled arrivals independent of completions.
            for i, item in enumerate(inputs):
                delay = t0+i/rate-perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(asyncio.create_task(send(i,item)))
                if i % 32 == 31:
                    await asyncio.sleep(0)
            await asyncio.gather(*tasks)
            elapsed = perf_counter()-t0
            metrics = scheduler.snapshot()
    records.sort(key=lambda r:r["request"])
    return records, {"arm":arm.name,"rate":rate,"repeat":repeat,**summarize(records,elapsed,metrics,slo_ms)}

@torch.inference_mode()
def precision_comparison(backends, source):
    predictions = {}
    for name, model in backends.items():
        predictions[name] = [p for i in range(0,len(source),8) for p in model.predict([r["text"] for r in source[i:i+8]])]
    fp, quant = predictions["fp32"], predictions["int8"]
    rec = [{"id":r["id"],"label":r["label"],"fp32":a.label,"int8":b.label,
            "fp32_probabilities":list(a.probabilities),"int8_probabilities":list(b.probabilities),
            "max_abs_prob_delta":max(abs(x-y) for x,y in zip(a.probabilities,b.probabilities))}
           for r,a,b in zip(source,fp,quant)]
    summary = {"n":len(rec),"fp32_accuracy":sum(r["fp32"]==r["label"] for r in rec)/len(rec),
               "int8_accuracy":sum(r["int8"]==r["label"] for r in rec)/len(rec),
               "prediction_agreement":sum(r["fp32"]==r["int8"] for r in rec)/len(rec),
               "mean_max_abs_prob_delta":float(np.mean([r["max_abs_prob_delta"] for r in rec])),
               "fp32_state_bytes":backends["fp32"].state_bytes(),"int8_state_bytes":backends["int8"].state_bytes()}
    return rec,summary

@torch.inference_mode()
def decode(model, prompt, tokens_to_generate, cached):
    """Fixed-length greedy decoding; measure engine computation, not streamed HTTP."""
    if tokens_to_generate < 2 or prompt.shape[1]+tokens_to_generate > model.config.context:
        raise ValueError("Decode exceeds context or generates fewer than two tokens")
    prefix=prompt.clone()
    cache=None
    times=[]
    emitted=[]
    for _ in range(tokens_to_generate):
        start=perf_counter()
        if cached:
            logits,cache=model.step(prefix if cache is None else prefix[:,-1:],cache)
        else:
            logits=model.next_logits(prefix)
        token=logits.argmax(-1,keepdim=True)
        prefix=torch.cat((prefix,token),dim=1)
        emitted.append(int(token.item()))
        times.append((perf_counter()-start)*1000)
    cache_bytes=sum(x.numel()*x.element_size() for pair in cache for x in pair) if cached else 0
    return emitted,times,cache_bytes

@torch.inference_mode()
def generation_benchmark(assets, router, source, count=16):
    model=load_decoder(assets/"pretrained.pt")
    rng=random.Random(543)
    result=[]
    for length in (16,32,64):
        choices=[r for r in source if len(router.tokenizer.encode(r["text"])) >= length-1]
        chosen=rng.sample(choices,min(count,len(choices)))
        for index,item in enumerate(chosen):
            prompt=torch.tensor([[router.tokenizer.bos_id()]+router.tokenizer.encode(item["text"])[:length-1]])
            if index==0:
                for mode in (False,True): decode(model,prompt,12,mode)
            paired={}
            for mode in ((False,True) if index%2==0 else (True,False)):
                emitted,times,cache_bytes=decode(model,prompt,12,mode)
                paired[mode]=emitted
                result.append({"mode":"kv_cache" if mode else "full_prefix","prompt_tokens":length,
                    "id":item["id"],"generated_tokens":len(emitted),"first_token_ms":times[0],
                    "mean_decode_token_ms":float(np.mean(times[1:])),"total_ms":sum(times),
                    "cache_bytes":cache_bytes,"tokens":emitted,"token_ms":times})
            if paired[False]!=paired[True]:
                raise RuntimeError(f"Cached decoder output mismatch: {item['id']}")
    return result

async def run(assets, config, out):
    out.mkdir(parents=True,exist_ok=True)
    source=rows(assets/"requests.jsonl")
    backends={p:Router(assets,p,threads=config["threads"]) for p in ("fp32","int8")}
    quant_records,quant=precision_comparison(backends,source)
    gen=generation_benchmark(assets,backends["fp32"],source,config["generation_prompts"])
    records=[]; trials=[]
    for repeat in range(config["repeats"]):
        for rate in config["rates"]:
            arms=list(ARMS)
            random.Random(2026+repeat*1000+rate).shuffle(arms)
            for arm in arms:
                r,s=await load_trial(backends[arm.precision],arm,source,rate,repeat,config["duration_s"],config["slo_ms"],config["deadline_ms"])
                records.extend(r);trials.append(s)
                print(f"{arm.name:13} {rate:4} rps repeat {repeat}: {s['success_fraction']:.1%} success; p95 {s['p95_ms'] or 0:.1f} ms; goodput {s['goodput_rps']:.1f}",flush=True)
    write_csv(out/"requests.csv",records)
    for filename,obj in (("precision.json",quant_records),("generation.json",gen),("summary.json",{
        "config":config,"arms":[asdict(a) for a in ARMS],"trials":trials,"precision":quant,
        "environment":{"python":platform.python_version(),"platform":platform.platform(),"torch":torch.__version__,
                       "quantized_engine":torch.backends.quantized.engine,"threads":torch.get_num_threads(),
                       "transport":"in-process HTTPX ASGITransport (no network)","cpu":platform.processor()}})):
        (out/filename).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    return trials
