"""Minimal ASGI service; no public deployment or authentication implied."""
from contextlib import asynccontextmanager
from dataclasses import asdict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from .scheduler import DeadlineExceeded, Overloaded, Scheduler, Unavailable

class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4096)
    timeout_ms: int = Field(default=100, ge=1, le=5000)
    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Text must not be blank")
        return value

def create_app(scheduler: Scheduler, model_id: str = "test") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        await scheduler.start()
        try:
            yield
        finally:
            await scheduler.close()
    app = FastAPI(title="Inference Systems Lab", lifespan=lifespan)

    @app.get("/health")
    async def health():
        if not scheduler.accepting:
            raise HTTPException(503, "Not ready")
        return {"status": "ready", "model": model_id}

    @app.get("/metrics")
    async def metrics():
        return scheduler.snapshot()

    @app.post("/predict")
    async def predict(request: PredictRequest):
        try:
            result = await scheduler.submit(request.text, request.timeout_ms)
        except Overloaded as e:
            raise HTTPException(429, str(e), headers={"Retry-After": "1"}) from None
        except DeadlineExceeded as e:
            raise HTTPException(504, str(e)) from None
        except Unavailable as e:
            raise HTTPException(503, str(e)) from None
        return asdict(result) | {"model": model_id}
    return app
