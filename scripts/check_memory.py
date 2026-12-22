"""Sample peak resident memory after warmup. Run one workload per process.

Use `python scripts/check_memory.py <workload>` on macOS or Linux. Compare
successive blocks of equal size. A steadily rising peak warrants investigation.
"""

import argparse
import asyncio
import gc
import resource
import sys

import ducky

LATE_ERROR = """
    SELECT CASE WHEN i = 250000 THEN error('late failure') ELSE i END AS x
    FROM range(260000) t(i)
"""


def sample(workload: str, completed: int) -> None:
    gc.collect()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = peak / (1024**2 if sys.platform == "darwin" else 1024)
    print(f"{workload:10} {completed:5} iterations   peak RSS {mib:8.1f} MiB", flush=True)


async def run(workload: str, block: int) -> None:
    with ducky.connect(threads=1) as con:
        con.execute("SET streaming_buffer_size = '64KB'")
        con.execute("CREATE VIEW observations AS SELECT i FROM range(262144) t(i)")
        stream = ducky.stream(
            "observations", fields={"x": ducky.vector("i")}, batch_size=1024, con=con
        )
        for i in range(1 + 3 * block):
            if workload == "epochs":
                rows = sum(len(batch["x"]) for batch in stream)
                assert rows == 262144
            elif workload == "queries":
                for n in range(100):
                    value = con.sql("SELECT ? + 1", parameters=[n]).fetchitem()
                    assert value == n + 1
            elif workload == "cancel":
                task = asyncio.create_task(
                    con.aexecute("SELECT sum(i % 7) FROM range(10000000000) t(i); SELECT 1")
                )
                await asyncio.sleep(0.01)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                else:
                    raise AssertionError("query completed before cancellation")
                value = con.sql("SELECT 1").fetchitem()
                assert value == 1
            else:
                result = con.sql(LATE_ERROR, streaming=True)
                first = result.fetchone()
                assert first == (0,)
                try:
                    if workload == "arrow":
                        result.arrow()
                    else:
                        result.to_numpy()
                except Exception as exc:
                    if "late failure" not in str(exc):
                        raise
                else:
                    raise AssertionError("expected a late failure")
                del result
            if i % block == 0:
                sample(workload, i)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=["epochs", "queries", "cancel", "arrow", "numpy"])
    parser.add_argument("--block", type=int, default=10)
    args = parser.parse_args()
    if args.block < 1:
        parser.error("--block must be positive")
    asyncio.run(run(args.workload, args.block))
