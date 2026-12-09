"""CLI for local service, load experiment, and report regeneration."""
from __future__ import annotations
import argparse
import asyncio
import json
from pathlib import Path
from .api import create_app
from .backend import Router
from .scheduler import Scheduler, Settings


def main():
    parser = argparse.ArgumentParser(prog="inference-lab")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--assets", type=Path, default=Path("assets"))
    serve.add_argument("--precision", choices=("fp32","int8"), default="fp32")
    serve.add_argument("--max-batch", type=int, default=8)
    serve.add_argument("--batch-wait-ms", type=float, default=2)
    serve.add_argument("--queue-capacity", type=int, default=64)
    serve.add_argument("--cache-capacity", type=int, default=0)
    serve.add_argument("--threads", type=int, default=1)
    serve.add_argument("--port", type=int, default=8000)
    bench = commands.add_parser("benchmark")
    bench.add_argument("--assets", type=Path, default=Path("assets"))
    bench.add_argument("--config", type=Path, default=Path("configs/reference.json"))
    bench.add_argument("--out", type=Path, default=Path("reports/local"))
    report = commands.add_parser("report")
    report.add_argument("--out", type=Path, default=Path("reports/local"))
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn
        backend = Router(args.assets, args.precision, args.threads)
        app = create_app(Scheduler(backend,Settings(args.max_batch,args.batch_wait_ms,args.queue_capacity,args.cache_capacity)),backend.identity)
        # Deliberately loopback-only. External exposure needs auth, TLS, and resource controls.
        uvicorn.run(app,host="127.0.0.1",port=args.port,workers=1)
    elif args.command == "benchmark":
        from .benchmark import run
        from .report import render
        config = json.loads(args.config.read_text())
        asyncio.run(run(args.assets,config,args.out))
        render(args.out)
    else:
        from .report import render
        render(args.out)
