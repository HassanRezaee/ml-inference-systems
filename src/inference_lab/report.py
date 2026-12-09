"""Render plots and a standalone HTML report from recorded benchmark results."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "serial_fp32": "Serial FP32",
    "batch_fp32": "Batch FP32",
    "batch_int8": "Batch INT8",
    "batch_cache": "Batch + response cache",
}


def aggregate(summary):
    """Keep each trial equally weighted; do not pool successful-request quantiles."""
    trials = summary["trials"]
    metrics = ("goodput_rps", "throughput_rps", "success_fraction", "slo_fraction_all",
               "p95_ms", "p99_ms", "cache_hit_fraction", "mean_batch", "dispatch_lag_p95_ms")
    groups = []
    for rate in summary["config"]["rates"]:
        for arm in summary["arms"]:
            selected = [t for t in trials if t["rate"] == rate and t["arm"] == arm["name"]]
            record = {"rate":rate,"arm":arm["name"],"trials":len(selected)}
            for m in metrics:
                values = [t[m] for t in selected if t[m] is not None]
                record[m] = mean(values) if values else None
                record[m+"_range"] = [min(values),max(values)] if values else None
            for m in ("requests","successes","rejected","timeouts","other_errors"):
                record[m] = sum(t[m] for t in selected)
            groups.append(record)
    return groups


def _finish(fig, out, name):
    fig.savefig(out/name,dpi=165,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def _lines(ax, groups, metric, scale=1):
    for arm, label in LABELS.items():
        rows = [r for r in groups if r["arm"] == arm and r[metric] is not None]
        if not rows:
            continue
        x = [r["rate"] for r in rows]
        y = [r[metric]*scale for r in rows]
        err = [[(r[metric]-r[metric+"_range"][0])*scale for r in rows],
               [(r[metric+"_range"][1]-r[metric])*scale for r in rows]]
        ax.errorbar(x,y,yerr=err,marker="o",capsize=3,label=label,linewidth=1.7)
    ax.set_xlabel("Offered load (requests/s)")
    ax.grid(alpha=.2)


def render(out: Path):
    out = Path(out)
    summary = json.loads((out/"summary.json").read_text())
    generation = json.loads((out/"generation.json").read_text())
    groups = aggregate(summary)
    quant = summary["precision"]
    config = summary["config"]
    slo = config["slo_ms"]
    rates = config["rates"]
    caption = "Points are trial means; whiskers span the observed trial range (not confidence intervals)."
    with plt.rc_context({"font.size":10,"axes.spines.top":False,"axes.spines.right":False}):
        fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
        fig.suptitle("Serving envelope | throughput and reliability",fontsize=15,fontweight="bold")
        _lines(axes[0],groups,"goodput_rps")
        axes[0].plot(rates,rates,"--",color=".55",linewidth=1,label="Offered load")
        axes[0].set_title(f"Goodput within {slo} ms")
        axes[0].set_ylabel("On-time successful requests/s")
        axes[0].legend(fontsize=8,loc="upper left")
        _lines(axes[1],groups,"success_fraction",100)
        axes[1].set_title("Successful responses / offered requests")
        axes[1].set_ylabel("Success rate (%)")
        axes[1].set_ylim(-3,105)
        _finish(fig,out,"serving_envelope.png")

        fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
        fig.suptitle("Tail latency | overload is not hidden",fontsize=15,fontweight="bold")
        _lines(axes[0],groups,"p95_ms")
        axes[0].axhline(slo,linestyle="--",color=".5",label=f"{slo} ms SLO")
        axes[0].set_title("95th percentile latency (successful responses)")
        axes[0].set_ylabel("Latency (ms)")
        axes[0].legend(fontsize=8)
        _lines(axes[1],groups,"slo_fraction_all",100)
        axes[1].set_title(f"All requests meeting the {slo} ms objective")
        axes[1].set_ylabel("On-time fraction (%)")
        axes[1].set_ylim(-3,105)
        _finish(fig,out,"tail_latency.png")

        fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
        fig.suptitle("Queueing and overload outcomes",fontsize=15,fontweight="bold")
        _lines(axes[0],groups,"mean_batch")
        axes[0].set_title("Mean executed microbatch size")
        axes[0].set_ylabel("Requests per model call")
        axes[0].legend(fontsize=8)
        high=max(rates)
        subset=[r for r in groups if r["rate"]==high]
        x=np.arange(len(subset)); bottom=np.zeros(len(subset))
        for key,label in (("successes","Successful"),("rejected","Queue full (429)"),("timeouts","Deadline (504)"),("other_errors","Other errors")):
            values=np.array([r[key]/r["requests"]*100 for r in subset])
            axes[1].bar(x,values,bottom=bottom,label=label,width=.62)
            bottom+=values
        axes[1].set_xticks(x,["Serial","Batch","INT8","Cache"],fontsize=9)
        axes[1].set_ylabel("Offered requests (%)")
        axes[1].set_title(f"Response outcomes at {high:,} requests/s")
        axes[1].legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2)
        _finish(fig,out,"overload.png")

        fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
        fig.suptitle("CPU quantization | compact weights, similar predictions",fontsize=15,fontweight="bold")
        vals=[quant["fp32_state_bytes"]/1024,quant["int8_state_bytes"]/1024]
        bars=axes[0].bar(["FP32","INT8 linear"],vals,width=.55)
        axes[0].bar_label(bars,fmt="%.1f KiB",padding=3)
        axes[0].set_ylim(0,max(vals)*1.18)
        axes[0].set_ylabel("Serialized state dictionary (KiB)")
        acc=[100*quant["fp32_accuracy"],100*quant["int8_accuracy"],100*quant["prediction_agreement"]]
        bars=axes[1].bar(["FP32 accuracy","INT8 accuracy","Agreement"],acc,width=.55)
        axes[1].bar_label(bars,fmt="%.1f%%",padding=3)
        axes[1].set_ylim(0,110)
        axes[1].set_ylabel("Held-out descriptions (%)")
        axes[1].set_title(f"Same {quant['n']} inputs; agreement is not accuracy")
        _finish(fig,out,"quantization.png")

        lengths=sorted(set(x["prompt_tokens"] for x in generation))
        fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
        fig.suptitle("Autoregressive decoding | key/value caching",fontsize=15,fontweight="bold")
        for mode,label in (("full_prefix","Full-prefix recompute"),("kv_cache","Incremental KV cache")):
            for ax,key in ((axes[0],"first_token_ms"),(axes[1],"mean_decode_token_ms")):
                samples=[[g[key] for g in generation if g["mode"]==mode and g["prompt_tokens"]==length] for length in lengths]
                ax.plot(lengths,[mean(s) for s in samples],marker="o",label=label,linewidth=1.7)
        for ax in axes:
            ax.set_xlabel("Input context length (tokens)")
            ax.set_ylabel("Engine latency (ms)")
            ax.set_xticks(lengths)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        axes[0].set_title("First generated token (prefill)")
        axes[1].set_title("Mean time per subsequent token")
        _finish(fig,out,"kv_decoding.png")

    (out/"aggregated.json").write_text(json.dumps(groups,indent=2,allow_nan=False)+"\n")
    images=[("serving_envelope.png",caption),("tail_latency.png","Successful-request percentiles exclude failures; the right panel includes every offered request."),("overload.png","Queue capacity is 64 waiting requests; there is one active inference worker."),("quantization.png","Serialized state size is not process memory or accelerator memory."),("kv_decoding.png","Decoder-only timings; no network or streaming server. Paired greedy token outputs match.")]
    def fig_markup(name, text):
        encoded=base64.b64encode((out/name).read_bytes()).decode()
        return f'<figure><img alt="{html.escape(name)}" src="data:image/png;base64,{encoded}"><figcaption>{html.escape(text)}</figcaption></figure>'
    def format_number(x): return "—" if x is None else f"{x:,.1f}"
    table="".join(f'<tr><td>{r["rate"]:,}</td><td>{html.escape(LABELS[r["arm"]])}</td><td>{100*r["success_fraction"]:.1f}%</td><td>{format_number(r["goodput_rps"])}</td><td>{format_number(r["p95_ms"])}</td><td>{r["rejected"]:,}</td><td>{r["timeouts"]:,}</td></tr>' for r in groups)
    env=html.escape(json.dumps(summary["environment"],indent=2))
    (out/"report.html").write_text(f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inference systems | Benchmark report</title><style>body{{max-width:1100px;margin:32px auto;padding:0 20px;font:16px/1.6 system-ui,sans-serif;color:#182331}}h1,h2{{line-height:1.2}}small,figcaption{{color:#52616c}}figure{{margin:30px 0;border-bottom:1px solid #ddd;padding-bottom:18px}}img{{width:100%;height:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}}th,td{{border-bottom:1px solid #ddd;text-align:right;padding:8px}}th:nth-child(2),td:nth-child(2){{text-align:left}}pre{{white-space:pre-wrap;background:#f5f6f7;padding:16px}}.scroll{{overflow-x:auto}}</style></head><body><small>ML INFERENCE SYSTEMS LAB · REFERENCE EXPERIMENT</small><h1>Serving, quantization and decoding</h1><p>{sum(t['requests'] for t in summary['trials']):,} offered requests · {len(summary['trials'])} trials · {quant['n']} held-out descriptions · {len(generation)//2} paired decoder measurements.</p><p>CPU, one inference worker, in-process HTTPX ASGI transport. The {slo} ms service-level objective includes scheduled-arrival lag. A hot-key workload favors caching. Results are measurements on this host, not a claim of production capacity.</p>{''.join(fig_markup(*im) for im in images)}<h2>Trial aggregates</h2><div class="scroll"><table><thead><tr><th>Offered/s</th><th>Configuration</th><th>Success</th><th>Goodput/s</th><th>Mean p95 (ms)</th><th>429 count</th><th>504 count</th></tr></thead><tbody>{table}</tbody></table></div><p>Rates and quantiles are means across trial-level statistics; counts are sums. Latency excludes unsuccessful responses; goodput and success fraction count all offered requests. Reproduction uses requests.csv, generation.json, precision.json and summary.json in this directory.</p><h2>Environment</h2><pre>{env}</pre><p>The decoder is a small trained research model; the experiment is about runtime behavior, not competitive model quality. GPU inference, paged KV allocation, multi-replica deployment and network load testing are out of scope.</p></body></html>''',encoding="utf-8")
