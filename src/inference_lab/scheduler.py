"""Bounded asynchronous microbatch scheduler for one synchronous inference worker."""
from __future__ import annotations
import asyncio
import math
from collections import OrderedDict
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Protocol
from .backend import Prediction

class Backend(Protocol):
    def predict(self, texts: list[str]) -> list[Prediction]: ...

class Overloaded(Exception): pass
class DeadlineExceeded(Exception): pass
class Unavailable(Exception): pass

@dataclass(frozen=True)
class Settings:
    max_batch: int = 8
    batch_wait_ms: float = 3.0
    queue_capacity: int = 64
    cache_capacity: int = 0
    def __post_init__(self):
        if self.max_batch < 1 or self.queue_capacity < 1 or not math.isfinite(self.batch_wait_ms) or self.batch_wait_ms < 0 or self.cache_capacity < 0:
            raise ValueError("Invalid scheduler settings")

@dataclass(frozen=True)
class Result:
    prediction: Prediction
    cached: bool
    batch_size: int
    queue_ms: float
    batch_ms: float

@dataclass
class Metrics:
    admitted: int = 0
    served: int = 0
    rejected: int = 0
    timed_out: int = 0
    cancelled: int = 0
    backend_errors: int = 0
    cache_hits: int = 0
    batches: int = 0
    model_items: int = 0
    model_ms: float = 0.0
    queue_peak: int = 0

@dataclass
class _Job:
    text: str
    enqueued: float
    deadline: float
    future: asyncio.Future[Result]

class Scheduler:
    def __init__(self, backend: Backend, settings: Settings):
        self.backend, self.settings = backend, settings
        self.queue: asyncio.Queue[_Job | None] = asyncio.Queue(maxsize=settings.queue_capacity)
        self.cache: OrderedDict[str, Prediction] = OrderedDict()
        self.metrics = Metrics()
        self.worker: asyncio.Task | None = None
        self.accepting = False

    async def start(self):
        if self.worker is not None:
            raise RuntimeError("Scheduler already started")
        self.accepting = True
        self.worker = asyncio.create_task(self._work())

    async def close(self):
        self.accepting = False
        if self.worker is not None:
            await self.queue.join()
            await self.queue.put(None)
            await self.worker
            self.worker = None
        self.cache.clear()

    def snapshot(self):
        return asdict(self.metrics) | {"queue_depth": self.queue.qsize(), "cache_entries": len(self.cache)}

    async def submit(self, text: str, timeout_ms: float) -> Result:
        if not self.accepting:
            raise Unavailable("Service is not accepting requests")
        if not math.isfinite(timeout_ms) or timeout_ms <= 0:
            raise ValueError("Deadline must be positive")
        start = perf_counter()
        if text in self.cache:
            self.metrics.admitted += 1
            self.metrics.served += 1
            self.metrics.cache_hits += 1
            self.cache.move_to_end(text)
            return Result(self.cache[text], True, 0, 0., 0.)
        future = asyncio.get_running_loop().create_future()
        job = _Job(text, start, start + timeout_ms / 1000, future)
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull:
            self.metrics.rejected += 1
            raise Overloaded("Inference queue full") from None
        self.metrics.admitted += 1
        self.metrics.queue_peak = max(self.metrics.queue_peak, self.queue.qsize())
        try:
            result = await asyncio.wait_for(future, timeout=max(0., job.deadline - perf_counter()))
            if perf_counter() > job.deadline:
                raise DeadlineExceeded("Deadline expired")
            self.metrics.served += 1
            return result
        except (TimeoutError, DeadlineExceeded):
            self.metrics.timed_out += 1
            future.cancel()
            raise DeadlineExceeded("Deadline expired") from None
        except asyncio.CancelledError:
            self.metrics.cancelled += 1
            future.cancel()
            raise
        except Unavailable:
            self.metrics.backend_errors += 1
            raise

    def _remember(self, text, prediction):
        if self.settings.cache_capacity:
            self.cache[text] = prediction
            self.cache.move_to_end(text)
            while len(self.cache) > self.settings.cache_capacity:
                self.cache.popitem(last=False)

    async def _work(self):
        while True:
            first = await self.queue.get()
            if first is None:
                self.queue.task_done()
                return
            jobs = [first]
            try:
                until = min(perf_counter() + self.settings.batch_wait_ms / 1000, first.deadline)
                while len(jobs) < self.settings.max_batch:
                    try:
                        # Prefer already queued work; wait only within the microbatch window.
                        job = self.queue.get_nowait()
                    except asyncio.QueueEmpty:
                        remaining = until - perf_counter()
                        if remaining <= 0:
                            break
                        try:
                            job = await asyncio.wait_for(self.queue.get(), remaining)
                        except TimeoutError:
                            break
                    assert job is not None  # sentinel only arrives after queue.join()
                    jobs.append(job)
                    until = min(until, job.deadline)
                now = perf_counter()
                active = []
                for j in jobs:
                    if j.future.done():
                        continue
                    if now >= j.deadline:
                        j.future.set_exception(DeadlineExceeded("Expired in queue"))
                    else:
                        active.append(j)
                if not active:
                    continue
                start = perf_counter()
                self.metrics.batches += 1
                self.metrics.model_items += len(active)
                try:
                    predictions = await asyncio.to_thread(self.backend.predict, [j.text for j in active])
                    if len(predictions) != len(active):
                        raise RuntimeError("Backend result count mismatch")
                except Exception:
                    for j in active:
                        if not j.future.done():
                            j.future.set_exception(Unavailable("Model execution failed"))
                    continue
                finally:
                    self.metrics.model_ms += (perf_counter() - start) * 1000
                end = perf_counter()
                for j, prediction in zip(active, predictions):
                    if j.future.done():
                        continue
                    if end >= j.deadline:
                        j.future.set_exception(DeadlineExceeded("Expired during inference"))
                    else:
                        self._remember(j.text, prediction)
                        j.future.set_result(Result(prediction, False, len(active), (start-j.enqueued)*1000, (end-start)*1000))
            finally:
                for _ in jobs:
                    self.queue.task_done()
