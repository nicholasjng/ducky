"""A bounded pool of connections to one database."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from ._aio import _drive
from ._core import Error

if TYPE_CHECKING:
    from ._core import Connection, Result

Parameters = list | tuple | dict[str, Any] | None


class _Waiter:
    """A borrower waiting for a connection, on a thread or on an event loop."""

    __slots__ = ("con", "error", "event", "future", "loop")

    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.con: Connection | None = None
        self.error: Error | None = None
        self.loop = loop
        self.event = threading.Event() if loop is None else None
        self.future: asyncio.Future[None] | None = loop.create_future() if loop else None

    def wake(self) -> bool:
        """Tell the borrower that ``con`` or ``error`` is set. False if it can no longer hear."""
        if self.event is not None:
            self.event.set()
            return True
        assert self.loop is not None
        try:
            self.loop.call_soon_threadsafe(self._resolve)
        except RuntimeError:  # the loop is closed
            return False
        return True

    def _resolve(self) -> None:
        assert self.future is not None
        if not self.future.done():
            self.future.set_result(None)


class Lease:
    """One borrowed connection, returned to the pool when the block ends.

    Use it with ``with`` on a thread and with ``async with`` on an event loop.
    """

    def __init__(self, pool: Pool, timeout: float | None) -> None:
        self._pool = pool
        self._timeout = timeout
        self._con: Connection | None = None

    def __enter__(self) -> Connection:
        self._con = self._pool.acquire(self._timeout)
        return self._con

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        con, self._con = self._con, None
        if con is not None:
            self._pool.release(con)

    async def __aenter__(self) -> Connection:
        self._con = await self._pool.aacquire(self._timeout)
        return self._con

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc_value, traceback)


class Pool:
    """At most ``size`` connections to one database, lent to threads and coroutines.

    A connection runs one query at a time, so concurrent queries need one connection each.
    The pool opens them when they are first needed, with :meth:`Connection.cursor`, and lends
    each to one borrower at a time. A borrower that finds none free waits its turn, in the
    order of arrival.

    The connections see the database's tables, functions and registered Arrow objects.
    They do not see the temporary tables or the session settings of the connection the pool
    was made from; ``init`` runs on each new connection to set it up.

    All queries share DuckDB's worker threads, whose number is the database's ``threads``
    setting, so a larger pool admits more queries at once without adding CPU threads.
    """

    def __init__(
        self,
        con: Connection,
        size: int = 4,
        *,
        init: Callable[[Connection], None] | None = None,
    ) -> None:
        if size < 1:
            raise ValueError(f"size must be >= 1; got {size}")
        self.size = size
        self._init = init
        # The pool's own handle on the database, so it outlives `con`.
        self._root: Connection | None = con.cursor()
        self._lock = threading.Lock()
        self._idle: list[Connection] = []
        self._opened = 0
        self._waiters: deque[_Waiter] = deque()

    # -- borrowing -------------------------------------------------------------------------

    def connection(self, timeout: float | None = None) -> Lease:
        """Borrow a connection for a ``with`` or ``async with`` block.

        The borrower commits or rolls back what it began: the next borrower gets the
        connection as it was left. A streaming result must be read inside the block.
        A connection that its borrower closed is not lent again.
        """
        return Lease(self, timeout)

    def acquire(self, timeout: float | None = None) -> Connection:
        """Borrow a connection, waiting up to ``timeout`` seconds for one. Pair with release()."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            con, waiter = self._take(None)
            if con is not None:
                return con
            if waiter is None:
                return self._open()
            assert waiter.event is not None
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not waiter.event.wait(left):
                self._abandon(waiter)
                raise TimeoutError(f"no connection became free within {timeout} s")
            if (con := self._granted(waiter)) is not None:
                return con

    async def aacquire(self, timeout: float | None = None) -> Connection:
        """Borrow a connection without blocking the event loop. Pair with release()."""
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        while True:
            con, waiter = self._take(loop)
            if con is not None:
                return con
            if waiter is None:
                # Opening a connection is microseconds of work, so it stays on the loop.
                return self._open()
            assert waiter.future is not None
            try:
                async with asyncio.timeout_at(deadline):
                    await waiter.future
            except BaseException as exc:
                # Also when cancelled: a connection granted meanwhile must not be lost.
                self._abandon(waiter)
                if isinstance(exc, TimeoutError):
                    raise TimeoutError(f"no connection became free within {timeout} s") from None
                raise
            if (con := self._granted(waiter)) is not None:
                return con

    def release(self, con: Connection) -> None:
        """Return a borrowed connection. The longest-waiting borrower gets it."""
        if con.closed:
            # Its borrower closed it, so the next one opens a connection in its place.
            self._uncount()
            return
        with self._lock:
            closed = self._root is None
            if not closed:
                while self._waiters:
                    waiter = self._waiters.popleft()
                    waiter.con = con
                    if waiter.wake():
                        return
                    waiter.con = None
                self._idle.append(con)
        if closed:
            con.close()

    # -- queries ---------------------------------------------------------------------------

    def execute(self, query: str, parameters: Parameters = None) -> Result:
        """Run ``query`` on a borrowed connection and return its materialized result.

        Safe to call from several threads at once: up to ``size`` queries run together.
        """
        with self.connection() as con:
            return con._query(query, parameters)

    async def aexecute(self, query: str, parameters: Parameters = None) -> Result:
        """Run ``query`` on a borrowed connection without blocking the event loop.

        Up to ``size`` coroutines run their queries together, where coroutines on one
        connection take turns.
        """
        async with self.connection() as con:
            # The lease is the connection's only user, so no turn is taken (see ducky._aio).
            return await _drive(con.make_pending(query, parameters, False))

    # -- lifetime --------------------------------------------------------------------------

    def close(self) -> None:
        """Close the idle connections, and the borrowed ones as they are returned.

        Borrowers that are waiting get an :class:`Error`.
        """
        with self._lock:
            root, self._root = self._root, None
            idle, self._idle = self._idle, []
            waiters, self._waiters = self._waiters, deque()
        for waiter in waiters:
            waiter.error = Error("ducky: the connection pool is closed")
            waiter.wake()
        for con in idle:
            con.close()
        if root is not None:
            root.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        with self._lock:
            state = "closed" if self._root is None else f"{len(self._idle)} idle"
            return f"Pool(size={self.size}, opened={self._opened}, {state})"

    # -- internals -------------------------------------------------------------------------

    def _take(
        self, loop: asyncio.AbstractEventLoop | None
    ) -> tuple[Connection | None, _Waiter | None]:
        """A free connection, or a place in the queue, or neither: then open a new one."""
        with self._lock:
            if self._root is None:
                raise Error("ducky: the connection pool is closed")
            if self._idle:
                return self._idle.pop(), None
            if self._opened < self.size:
                self._opened += 1
                return None, None
            waiter = _Waiter(loop)
            self._waiters.append(waiter)
            return None, waiter

    def _open(self) -> Connection:
        """Open the connection that _take() counted."""
        con = None
        try:
            with self._lock:
                root = self._root
            if root is None:
                raise Error("ducky: the connection pool is closed")
            con = root.cursor()
            if self._init is not None:
                self._init(con)
            return con
        except BaseException:
            if con is not None:
                con.close()
            self._uncount()
            raise

    def _uncount(self) -> None:
        """Forget a connection that is gone, and wake a waiter to open one in its place."""
        with self._lock:
            self._opened -= 1
            while self._waiters and not self._waiters.popleft().wake():
                pass

    def _abandon(self, waiter: _Waiter) -> None:
        """Stop waiting. A connection granted meanwhile goes back to the pool."""
        with self._lock:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            con, waiter.con = waiter.con, None
        if con is not None:
            self.release(con)

    def _granted(self, waiter: _Waiter) -> Connection | None:
        """What a woken waiter got. None: nothing yet, so it takes its chance again."""
        if waiter.error is not None:
            raise waiter.error
        return waiter.con


def pool(
    con: Connection, size: int = 4, *, init: Callable[[Connection], None] | None = None
) -> Pool:
    """Behind :meth:`Connection.pool`."""
    return Pool(con, size, init=init)
