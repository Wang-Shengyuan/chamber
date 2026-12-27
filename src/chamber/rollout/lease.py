"""Interactive scalar episodes on the same checkout path as callback episodes."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from chamber.rollout.coalescing import Checkout, EpisodePool
from chamber.rollout.protocol import RolloutRequest, StepResult, VerifyResult
from chamber.rollout.wire import WorkerCallError, WorkerCrashedError
from chamber.rollout.worker_group import wait_cleanup

if TYPE_CHECKING:
    from chamber.rollout.single_pool import WarmWorldPool
    from chamber.rollout.warm_pool import MultiTaskWorldPool


class WorldSession:
    """An already-reset world, valid only inside its pool's lease context."""

    def __init__(self, checkout: Checkout, observation: dict[str, Any]) -> None:
        self._checkout = checkout
        self._initial = observation
        self._lock = asyncio.Lock()
        self._closed = False
        self._verdict: VerifyResult | None = None

    def _check_open(self) -> None:
        if self._closed or self._checkout.broken:
            raise RuntimeError("world session is closed")

    @property
    def initial_observation(self) -> dict[str, Any]:
        self._check_open()
        return self._initial

    @asynccontextmanager
    async def _operation(self, *, final: bool = False) -> AsyncIterator[None]:
        async with self._lock:
            self._check_open()
            if not final and self._verdict is not None:
                raise RuntimeError("world session already verified")
            try:
                yield
            except BaseException as exc:
                # A caller may catch the failure before leaving the lease.
                self._checkout.failed(exc)
                raise

    async def step(self, action: Any) -> StepResult:
        async with self._operation():
            return await self._checkout.worker.step(action)

    async def step_chunk(self, actions: Sequence[Any]) -> StepResult:
        async with self._operation():
            return await self._checkout.worker.step_chunk(actions)

    async def verify(self) -> VerifyResult:
        """Finalize once. Subsequent reads reuse the same verdict."""
        async with self._operation(final=True):
            if self._verdict is None:
                self._verdict = await self._checkout.worker.verify()
            return self._verdict

    async def _close(self) -> None:
        self._closed = True
        if self._lock.locked():
            # Do not hand a slot back while a separately scheduled call owns its wire.
            await wait_cleanup(asyncio.create_task(self._drain()))

    async def _drain(self) -> None:
        async with self._lock:
            pass


@asynccontextmanager
async def lease_session(
    pool: "WarmWorldPool | MultiTaskWorldPool", request: RolloutRequest
) -> AsyncIterator[WorldSession]:
    caller_error = None
    async with EpisodePool(pool).checkout(request, scalar_only=True) as checkout:
        obs = await checkout.worker.reset(request.seed, request.physical_options)
        session = WorldSession(checkout, obs)
        try:
            yield session
        except (WorkerCallError, WorkerCrashedError, OSError):
            # Keep explicit worker and transport failures on the common health path.
            raise
        except Exception as exc:
            # All operations go through _operation, which already recorded any wire
            # failure. A caller abort between operations leaves no outstanding call.
            caller_error = exc
        finally:
            await session._close()
    if caller_error is not None:
        raise caller_error
