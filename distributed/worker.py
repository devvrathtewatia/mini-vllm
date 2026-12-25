"""
distributed/worker.py
A standalone stateless inference worker node.
Exposes a lightweight FastAPI server with /generate and /health.
Designed to be launched as multiple independent processes, each
serving requests from the distributed router (distributed/router.py).

Launch examples:
    python -m distributed.worker --port 8001
    python -m distributed.worker --port 8002

The router will discover these via its registry.
"""
import argparse
import os
import sys

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

# Allow running as module from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server.batching import DynamicBatcher, QueueFullError, ShuttingDownError
from server.disconnect import ClientDisconnectedError, cancel_on_disconnect
from server.model import InvalidRequestError, get_engine

app = FastAPI(title="ML Inference Worker")

# Worker identity (set at start)
WORKER_ID = os.getenv("WORKER_ID", "worker-0")
WORKER_PORT = int(os.getenv("WORKER_PORT", "8001"))

batcher: DynamicBatcher | None = None


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50


class GenerateResponse(BaseModel):
    text: str
    latency_ms: float
    tokens_generated: int  # benchmark/benchmark.py needs this through the router too
    worker_id: str  # Includes the worker identity so we can verify routing


@app.on_event("startup")
async def startup():
    """Preload the model and start this worker's batcher."""
    global batcher
    print(f"[Worker {WORKER_ID}] Loading model...")
    engine = get_engine()
    batcher = DynamicBatcher(
        engine_generate_batch_fn=engine.generate_batch,
        max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "8")),
        max_queue_size=int(os.getenv("MAX_QUEUE_SIZE", "128")),
        validate_fn=engine.validate,
    )
    batcher.start()
    print(f"[Worker {WORKER_ID}] Ready on port {WORKER_PORT}")


@app.on_event("shutdown")
async def shutdown():
    if batcher:
        await batcher.stop()


@app.get("/health")
async def health():
    return {"status": "ok", "worker_id": WORKER_ID, "port": WORKER_PORT}


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest, request: Request):
    try:
        done = await cancel_on_disconnect(
            request, batcher.process_request(req.prompt, req.max_new_tokens)
        )
        return GenerateResponse(
            text=done.result.text,
            latency_ms=done.latency_ms,
            tokens_generated=len(done.result.token_ids),
            worker_id=WORKER_ID,
        )
    except InvalidRequestError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except QueueFullError as e:
        raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "1"})
    except ShuttingDownError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ClientDisconnectedError as e:
        raise HTTPException(status_code=499, detail=str(e))  # nobody receives this
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference Worker Node")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--worker-id", type=str, default=None)
    args = parser.parse_args()

    WORKER_PORT = args.port
    WORKER_ID = args.worker_id or f"worker-{args.port}"
    os.environ["WORKER_ID"] = WORKER_ID
    os.environ["WORKER_PORT"] = str(WORKER_PORT)

    uvicorn.run(app, host="0.0.0.0", port=WORKER_PORT)
