import asyncio
from typing import Any, Coroutine

from fastapi import Request


class ClientDisconnectedError(Exception):
    """The client closed the connection before its response was ready."""


async def cancel_on_disconnect(request: Request, work: Coroutine) -> Any:
    """Await work, but cancel it if the HTTP client goes away first.

    FastAPI doesn't cancel a handler when its client disconnects, so without
    this an abandoned request would keep its place in the queue.
    """
    async def disconnected():
        # The body has been read already, so the only message left is the disconnect
        while (await request.receive())["type"] != "http.disconnect":
            pass

    work_task = asyncio.ensure_future(work)
    disconnect_task = asyncio.ensure_future(disconnected())
    try:
        await asyncio.wait({work_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED)
        if work_task.done():
            return work_task.result()
        raise ClientDisconnectedError("client closed the connection")
    finally:
        work_task.cancel()
        disconnect_task.cancel()
        await asyncio.gather(work_task, disconnect_task, return_exceptions=True)
