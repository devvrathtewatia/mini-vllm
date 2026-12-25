import asyncio
import time
from collections import deque
from typing import Any, Callable, List, NamedTuple, Optional, Sequence


class QueueFullError(Exception):
    """The waiting queue is at capacity; the caller should retry later."""


class ShuttingDownError(Exception):
    """The batcher stopped before this request could finish."""


class Completion(NamedTuple):
    result: Any
    latency_ms: float     # joining the queue to the result being ready
    queue_ms: float       # joining the queue to its batch starting
    enqueued_at: float    # time.perf_counter() reading


class RequestItem:
    def __init__(self, prompt: str, max_new_tokens: int):
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        # Future to send the result back to the API handler
        self.future = asyncio.get_running_loop().create_future()
        self.enqueue_time = time.perf_counter()
        self.start_time = 0.0


class RequestQueue:
    """A bounded FIFO queue whose waiting items can be removed.

    asyncio.Queue has no public way to remove an item from the middle, so a
    cancelled request would hold its place until the worker reached it. Use this
    from one event loop, with one consumer.
    """

    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self._items: deque[RequestItem] = deque()
        self._has_items = asyncio.Event()

    def qsize(self) -> int:
        return len(self._items)

    def empty(self) -> bool:
        return not self._items

    def put_nowait(self, item: RequestItem):
        if len(self._items) >= self.maxsize:
            raise QueueFullError(f"queue is full ({self.maxsize} waiting requests)")
        self._items.append(item)
        self._has_items.set()

    def get_nowait(self) -> RequestItem:
        item = self._items.popleft()
        self._update_event()
        return item

    def discard(self, item: RequestItem):
        """Free the item's place. Does nothing if it is no longer waiting."""
        try:
            self._items.remove(item)
        except ValueError:
            return
        self._update_event()

    async def wait_for_item(self):
        """Wait until something is queued, without taking it."""
        await self._has_items.wait()

    def _update_event(self):
        if not self._items:
            self._has_items.clear()


class DynamicBatcher:
    """Groups waiting requests into batches and runs them one batch at a time.

    Every accepted request ends in a result or an exception, including when the
    engine fails or the batcher stops. Requests that can't be accepted fail
    immediately with QueueFullError or ShuttingDownError.

    engine_generate_batch_fn(prompts, limits) returns one result per prompt.
    validate_fn(prompt, max_new_tokens) raises if a request is invalid.
    """

    def __init__(
        self,
        engine_generate_batch_fn: Callable[[List[str], List[int]], Sequence[Any]],
        max_batch_size: int = 8,
        timeout_ms: int = 20,
        max_queue_size: int = 128,
        validate_fn: Optional[Callable[[str, int], None]] = None,
    ):
        if max_batch_size < 1 or max_queue_size < 1:
            raise ValueError("max_batch_size and max_queue_size must be at least 1")
        self.engine_generate_batch_fn = engine_generate_batch_fn
        self.validate_fn = validate_fn
        self.max_batch_size = max_batch_size
        self.max_queue_size = max_queue_size
        self.timeout_s = timeout_ms / 1000.0

        self.queue = RequestQueue(maxsize=max_queue_size)
        self.worker_task: asyncio.Task | None = None
        self._stopping = False
        self._batch_running = False

    def start(self):
        if self.worker_task is None:
            self._stopping = False
            self.worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self, grace_period_s: float = 30.0):
        """Stop accepting work, fail queued requests, let the running batch finish.

        If the running batch takes longer than grace_period_s, its requests fail
        too. The engine thread itself can't be interrupted.
        """
        self._stopping = True
        self._fail_queued()
        if self.worker_task is not None:
            if self._batch_running:
                await asyncio.wait({self.worker_task}, timeout=grace_period_s)
            self.worker_task.cancel()
            await asyncio.gather(self.worker_task, return_exceptions=True)
            self.worker_task = None

    async def process_request(self, prompt: str, max_new_tokens: int) -> Completion:
        """Queue one request and wait for its result."""
        return (await self.process_many([prompt], max_new_tokens))[0]

    async def process_many(
        self, prompts: List[str], max_new_tokens: int
    ) -> List[Completion]:
        """Queue several requests, all or none, and wait for every result."""
        if self.validate_fn is not None:
            for prompt in prompts:
                self.validate_fn(prompt, max_new_tokens)
        if self._stopping:
            raise ShuttingDownError("server is shutting down")
        if self.queue.qsize() + len(prompts) > self.max_queue_size:
            raise QueueFullError(f"queue is full ({self.max_queue_size} waiting requests)")

        items = [RequestItem(prompt, max_new_tokens) for prompt in prompts]
        for item in items:
            self.queue.put_nowait(item)

        async def wait(item: RequestItem) -> Completion:
            result = await item.future
            return Completion(
                result=result,
                latency_ms=(time.perf_counter() - item.enqueue_time) * 1000,
                queue_ms=(item.start_time - item.enqueue_time) * 1000,
                enqueued_at=item.enqueue_time,
            )

        # Collect every outcome before raising, so no failure goes unobserved
        try:
            outcomes = await asyncio.gather(*(wait(i) for i in items), return_exceptions=True)
        finally:
            # If the caller was cancelled, free its places in the queue. Requests
            # already in a batch are skipped or ignored by _process_batch.
            for item in items:
                item.future.cancel()
                self.queue.discard(item)
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
        return outcomes

    def _fail_queued(self):
        while not self.queue.empty():
            self._fail([self.queue.get_nowait()], ShuttingDownError("server is shutting down"))

    @staticmethod
    def _fail(items: List[RequestItem], error: Exception):
        for item in items:
            if not item.future.done():
                item.future.set_exception(error)

    async def _worker_loop(self):
        """Background task that groups requests into batches."""
        while not self._stopping:
            batch: List[RequestItem] = []
            try:
                await self._collect(batch)
                self._batch_running = True
                await self._process_batch(batch)
            finally:
                self._batch_running = False
                # Only reached with unfinished requests when the worker is cancelled
                self._fail(batch, ShuttingDownError("server is shutting down"))

    async def _collect(self, batch: List[RequestItem]):
        """Fill batch until it is full or the wait window closes.

        Requests that are already waiting always join, even with a window of 0.
        """
        await self.queue.wait_for_item()
        deadline = time.perf_counter() + self.timeout_s
        while True:
            while len(batch) < self.max_batch_size and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            time_left = deadline - time.perf_counter()
            if len(batch) == self.max_batch_size or time_left <= 0:
                return
            try:
                await asyncio.wait_for(self.queue.wait_for_item(), timeout=time_left)
            except asyncio.TimeoutError:
                return

    async def _process_batch(self, batch: List[RequestItem]):
        """Run the batch through the inference engine and resolve the futures."""
        # Skip requests whose caller has already gone away
        batch = [item for item in batch if not item.future.done()]
        if not batch:
            return
        start_time = time.perf_counter()
        for item in batch:
            item.start_time = start_time
        try:
            results = await asyncio.get_running_loop().run_in_executor(
                None,
                self.engine_generate_batch_fn,
                [item.prompt for item in batch],
                [item.max_new_tokens for item in batch],
            )
            if len(results) != len(batch):
                raise RuntimeError(f"engine returned {len(results)} results for {len(batch)} requests")
        except Exception as e:
            self._fail(batch, e)
            return
        for item, result in zip(batch, results):
            if not item.future.done():
                item.future.set_result(result)
