import asyncio
import threading

import pytest
from httpx import ASGITransport, AsyncClient

from inference_lab.api import create_app
from inference_lab.backend import Prediction
from inference_lab.scheduler import DeadlineExceeded, Overloaded, Scheduler, Settings, Unavailable


class RecordingBackend:
    def __init__(self, gate=None, fail=False, mismatch=False):
        self.gate, self.fail, self.mismatch = gate, fail, mismatch
        self.started = threading.Event()
        self.calls = []

    def predict(self, texts):
        self.calls.append(list(texts))
        self.started.set()
        if self.gate is not None and not self.gate.wait(2):
            raise RuntimeError("Test gate timed out")
        if self.fail: raise RuntimeError("private error detail")
        if self.mismatch: return []
        return [Prediction(text, (1.,), 3) for text in texts]


async def wait_started(backend):
    assert await asyncio.to_thread(backend.started.wait, 1)


@pytest.mark.parametrize("settings", [{"max_batch":0},{"batch_wait_ms":-1},{"batch_wait_ms":float('nan')},{"queue_capacity":0},{"cache_capacity":-1}])
def test_settings(settings):
    with pytest.raises(ValueError): Settings(**settings)


async def test_lifecycle_and_validation():
    s = Scheduler(RecordingBackend(),Settings(1,0))
    with pytest.raises(Unavailable): await s.submit("a",100)
    await s.start()
    with pytest.raises(RuntimeError): await s.start()
    with pytest.raises(ValueError): await s.submit("a",0)
    with pytest.raises(ValueError): await s.submit("a",float('inf'))
    await s.close()
    await s.close()
    with pytest.raises(Unavailable): await s.submit("a",100)


async def test_batch_order():
    b = RecordingBackend()
    s = Scheduler(b,Settings(4,20))
    await s.start()
    try:
        result = await asyncio.gather(*(s.submit(str(i),500) for i in range(4)))
        assert [r.prediction.label for r in result] == list(map(str, range(4)))
        assert b.calls == [list(map(str,range(4)))]
        assert all(r.batch_size == 4 and not r.cached for r in result)
        assert s.snapshot()['model_items'] == s.snapshot()['served'] == 4
    finally: await s.close()


async def test_cache_lru():
    b = RecordingBackend()
    s = Scheduler(b,Settings(1,0,2,2))
    await s.start()
    try:
        for key in ("a","b","a","c"): await s.submit(key,500)
        assert list(s.cache) == ["a","c"]
        assert (await s.submit("a",500)).cached
        assert not (await s.submit("b",500)).cached
        assert b.calls == [["a"],["b"],["c"],["b"]]
        assert s.snapshot()['cache_hits'] == 2
    finally: await s.close()
    assert not s.cache


async def test_queue_rejection_and_drain():
    gate = threading.Event(); b = RecordingBackend(gate)
    s = Scheduler(b,Settings(1,0,1))
    await s.start()
    tasks=[]
    try:
        tasks.append(asyncio.create_task(s.submit("a",1000)))
        await wait_started(b)
        tasks.append(asyncio.create_task(s.submit("b",1000)))
        await asyncio.sleep(0)
        with pytest.raises(Overloaded): await s.submit("c",1000)
        close = asyncio.create_task(s.close())
        await asyncio.sleep(0)
        with pytest.raises(Unavailable): await s.submit("d",1000)
        gate.set()
        result = await asyncio.gather(*tasks)
        assert [r.prediction.label for r in result] == ["a","b"]
        await close
        assert s.snapshot()['queue_peak'] == 1
        assert s.snapshot()['rejected'] == 1
    finally:
        gate.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await s.close()


async def test_deadline_discards_queued_and_inflight():
    gate = threading.Event(); b = RecordingBackend(gate)
    s = Scheduler(b,Settings(1,0,4,4))
    await s.start()
    t = asyncio.create_task(s.submit("slow",50))
    try:
        await wait_started(b)
        with pytest.raises(DeadlineExceeded): await s.submit("queued",5)
        with pytest.raises(DeadlineExceeded): await t
        gate.set()
        await s.queue.join()
        assert b.calls == [["slow"]]
        assert not s.cache
        assert s.snapshot()['timed_out'] == 2
    finally:
        gate.set(); await s.close()


async def test_cancelled_job_not_executed():
    gate=threading.Event(); b=RecordingBackend(gate)
    s=Scheduler(b,Settings(1,0,4))
    await s.start()
    first=asyncio.create_task(s.submit("a",1000))
    try:
        await wait_started(b)
        pending=asyncio.create_task(s.submit("b",1000))
        await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError): await pending
        gate.set(); await first; await s.queue.join()
        assert b.calls == [["a"]]
        assert s.snapshot()['cancelled'] == 1
    finally: gate.set(); await s.close()


@pytest.mark.parametrize('mismatch',[False,True])
async def test_backend_failure_does_not_kill_worker(mismatch):
    b=RecordingBackend(fail=not mismatch,mismatch=mismatch)
    s=Scheduler(b,Settings(1,0)); await s.start()
    try:
        with pytest.raises(Unavailable,match="Model execution failed"): await s.submit("a",500)
        b.fail=b.mismatch=False
        assert (await s.submit("b",500)).prediction.label == "b"
        assert s.snapshot()['backend_errors']==1
    finally: await s.close()


async def test_http_routes_and_schema():
    s=Scheduler(RecordingBackend(),Settings(1,0,4,2)); app=create_app(s,"fixture")
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as c:
        assert (await c.get('/health')).status_code==503
        async with app.router.lifespan_context(app):
            assert (await c.get('/health')).json()=={'status':'ready','model':'fixture'}
            for bad in ({},{'text':' '},{'text':'a','timeout_ms':0},{'text':'a'*4097}):
                assert (await c.post('/predict',json=bad)).status_code==422
            assert (await c.post('/predict',json={'text':'a'})).json()['prediction']['label']=='a'
            assert (await c.post('/predict',json={'text':'a'})).json()['cached']
            assert (await c.get('/metrics')).json()['cache_hits']==1


async def test_http_deadline_overload_and_failure():
    gate=threading.Event(); b=RecordingBackend(gate)
    s=Scheduler(b,Settings(1,0,1)); app=create_app(s)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as c:
            t=asyncio.create_task(c.post('/predict',json={'text':'a','timeout_ms':100}))
            try:
                await wait_started(b)
                q=asyncio.create_task(c.post('/predict',json={'text':'b','timeout_ms':20}))
                for _ in range(50):
                    if s.queue.qsize(): break
                    await asyncio.sleep(.001)
                result=await c.post('/predict',json={'text':'c'})
                assert result.status_code==429 and result.headers['Retry-After']=='1'
                assert (await q).status_code==504
                assert (await t).status_code==504
                gate.set(); await s.queue.join()
                b.fail=True
                result=await c.post('/predict',json={'text':'d','timeout_ms':1000})
                assert result.status_code==503 and 'private error detail' not in result.text
            finally: gate.set()
