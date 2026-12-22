# Bindings benchmark pass, 22 December 2026

## Did stabilisation cost throughput?

No significant change showed up in the seven cases below. Keep the lifetime
fixes. The comparison measures the combined effect of all four stabilisation
commits. A smaller effect from one change could be hidden by another.

| Median wall time | Before `95eb1455` | After `b2f5becc` | Change |
|---|---:|---:|---:|
| Fetch and drop a scalar result | 12.16 µs | 12.15 µs | −0.02% |
| Reused prepared statement | 11.90 µs | 11.98 µs | +0.68% |
| Pending result, synchronous drive | 12.32 µs | 12.35 µs | +0.22% |
| NumPy view of a 2,048-row chunk | 15.00 µs | 14.95 µs | −0.32% |
| Bind two integers and fetch one row | 35.95 µs | 35.95 µs | −0.02% |
| NumPy export, 1M rows | 1.736 ms | 1.749 ms | +0.74% |
| Batch iteration, 1M rows | 2.207 ms | 2.233 ms | +1.17% |

Both revisions were built separately from jj snapshots with identical release
flags, nanobind and DuckDB static libraries. Each ran in four separate processes
with two repetitions per case. The starting revision alternated by round.
`mew compare --metric real_time` classified all seven differences as
insignificant. Percentages use unrounded timings.

I also compared the two slowest relative cases against the earlier Ducky
build. Connection setup moved from 9.51 to 9.66 ms (+1.6%, inconclusive).
For 1M rows in Polars, mew flagged a 2.4% slowdown (1.775 to 1.817 ms).
An independent repeat with eight fresh processes per revision and one
sample per process reversed direction (−1.8%, inconclusive). The small
revision difference did not reproduce. The larger cross-engine gap below did.

## Comparison with duckdb-python

The initial screen ran all 47 shared cases in three rounds, starting a fresh
process per engine each round. Ducky had a lower median in 45. With only three
samples each, treat this as a screen for profiling candidates. Several tests
use different conversion paths and some share an implementation. For example,
Ducky's `fetchnumpy()` calls `to_numpy()`. Batch iteration yields NumPy arrays
in Ducky and Arrow batches in duckdb-python.

| Case | duckdb-python | Ducky |
|---|---:|---:|
| Bind two integers and fetch a row | 107.70 µs | 36.73 µs |
| Bind a list of 100k integers | 22.14 ms | 6.96 ms |
| Fetch 1M Python tuples | 208.14 ms | 138.18 ms |
| Native NumPy export, 1M rows | 3.72 ms | 1.75 ms |
| Torch export, 1M rows | 3.68 ms | 1.80 ms |
| Arrow table, 1M rows | 1.13 ms | 1.01 ms |
| Arrow scan and aggregate, 1M rows | 1.04 ms | 0.66 ms |
| Arrow bulk insert, 1M rows | 3.27 ms | 2.31 ms |
| Parameterized row inserts, 100k rows | 8.43 s | 7.33 s |

Prefer bulk ingestion for training data. The row-insert case prepares a
statement outside timing for Ducky and calls `executemany()` for duckdb-python.
The bulk case uses an Arrow source on both sides. Input sizes differ by a
factor of ten, so compare rates when choosing an ingestion path.

### Profiling priorities

For four cases I added two rounds with three repetitions per engine,
reversing the engine order between rounds. These medians pool all nine
observations per engine. Repetitions within a process share its state.

| Priority | Case | duckdb-python | Ducky | Change |
|---|---|---:|---:|---:|
| 1 | Polars, 1M rows | 1.248 ms | 1.793 ms | +43.6% |
| 2 | Open and close an in-memory database | 8.54 ms | 9.51 ms | +11.4% |
| Low | Batch iteration, 1M rows | 2.386 ms | 2.184 ms | −8.5% |
| Low | Arrow reader, 1M rows | 2.345 ms | 2.250 ms | −4.0% |

**Polars.** The current Ducky result path was faster than duckdb-python
at 10k and 100k rows. To isolate the reversal at 1M, I timed two Ducky
paths with the same SQL and checked schema, shape and values before timing.
Five interleaved repetitions gave these medians.

| Rows | `con.execute(query).pl()` | `pl.from_arrow(con.arrow(query))` |
|---:|---:|---:|
| 10k | 109 µs | 115 µs |
| 100k | 261 µs | 252 µs |
| 1M | 1.814 ms | 1.148 ms |

For large numeric projections, the direct Arrow path cut wall time by 37%.
It bypasses normal result materialization and changes how Polars imports
the data. Profile those two stages separately before attributing the gain.
Test nullable, string and nested columns before generalizing. Existing
`Result.pl()` calls must respect a partially consumed cursor, and rerunning
a query could repeat side effects.

**Connection setup.** The gap is about 1 ms per new database. Reuse an open
connection or loader in training loops. Separate database startup from opening
a cursor on an existing instance before changing the connection code.

**Batch reading.** The Arrow reader difference was inconclusive in mew.
Both batch tests process 2,048 rows per batch. Only the Arrow reader
comparison uses the same output format.

## Training workloads

The January 2023 NYC taxi example took **91.71 ms with Ducky** and
**198.13 ms with duckdb-python** across three alternating rounds. These
timings cover the chronological feature query, array conversion and
synchronized JAX transfer of 2,917,415 rows. Preparation and model training
are excluded. Ducky routes folds and stacks columns in one pass. The
duckdb-python example slices and stacks in NumPy.

The Ducky-only CPU suite used three repetitions per case. A 65,539-row
epoch took 4.66 ms for 16 float features and 15.77 ms for 129 integer
tokens per row. Reusing the loader cut first-batch latency from 16.00 ms
to 5.68 ms. Restoring a halfway checkpoint took 19.29 ms because it replays
the skipped batches. SQL sequence window generation took 14.91 ms.

For 16 next-token SGD updates, resident batches took 157.14 ms and streaming
took 166.37 ms (+5.9%). The loader-only token run took 23.54 ms with shuffle
and 18.33 / 18.11 ms with prefetch depths two / four. Benchmark prefetch
with the intended training loop before tuning it.

## Environment and data

Apple M1 Pro, 10 CPUs, Python 3.15.3 with the GIL, mew-bench 0.5.0,
NumPy 2.5.5, PyArrow 26.0.1, Polars 2.2.0, pandas 3.1.2, Torch 2.15.0
and JAX 0.12.1. The engine comparison used Ducky 0.1.0 at `b2f5becc`
with DuckDB v2.1.0-dev0 and duckdb-python 2.0.1. The engine versions
differ, so timings include engine and binding differences.

[All shared case medians in microseconds](benchmark-pass.csv) include
the additional observations for the four repeated cases. A positive
delta means Ducky took longer. See the [benchmark commands](../benchmarks/README.md#bindings-and-result-ownership)
to repeat the measurements.

## Direct Polars follow-up

The new `con.pl(query)` collects the Arrow stream directly into Polars.
The earlier measurements above used a PyArrow intermediate for the
experimental direct path. The engine benchmark now uses the public
`con.pl(query)` method for Ducky and keeps `con.sql(query).pl()` for DuckDB.

| Rows | Ducky result | Ducky direct | Direct vs duckdb-python |
|---:|---:|---:|---:|
| 10k | 110 µs | 108 µs | −46.0% |
| 100k | 246 µs | 250 µs | −31.4% |
| 1M | 1.712 ms | 0.986 ms | −16.1% |

Ducky timings are medians of five randomly interleaved repetitions of
`bench_polars.py`. The last column comes from a separate mew real-time
comparison of `bench_select_pl` over three rounds with two repetitions each.
At 1M rows the direct path cut time by 42% within Ducky. Both paths were
close at smaller sizes. These timings cover three numeric columns. Tests
also check correctness for nullable strings, lists, structs and empty results.
