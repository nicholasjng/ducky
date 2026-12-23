# Training data benchmarks

Run from the repository root with the test and bench dependency groups installed.
The training suite generates temporary Parquet shards locally. No model or corpus download is required.

```sh
uv sync --group test --group bench
export PATH="$PWD/.venv/bin:$PATH"
mew run benchmarks/bench_training.py -t training --repetitions 5 -o /tmp/training.jsonl
mew run benchmarks/bench_training.py -t workers --repetitions 5
mew run benchmarks/bench_training.py -t train_step --repetitions 5
DUCKY_BENCH_DEVICE=mps mew run benchmarks/bench_training.py -t train_step --repetitions 5
DUCKY_BENCH_DEVICE=mps mew run benchmarks/bench_training.py -t sustained --repetitions 3
```

Choose CPU (default), MPS or CUDA on a supported host. Use the same device, thread
settings and package versions for both runs. To compare revisions, save the second
training result under a different name and run
`mew compare --metric real_time /tmp/training.jsonl /tmp/after.jsonl`.

## What each case measures

The loader reads 65,539 rows from four shards in batches of 256. The uneven
row count exercises partial batches. Before timing full epochs, the suite
checks the shape and verifies that every ID appears exactly once. Timings
use wall time so background work counts. Setup and verification warm the
filesystem cache. Report the first batch separately from steady-state rates.

| Case | Work per timed iteration | Throughput unit |
|---|---|---|
| Matrix | One epoch of 16 float32 features | rows/s |
| Tensor | One epoch of 129 int32 tokens, plain, shuffled with a 16-batch buffer, or prefetched by 2 or 4 batches | rows/s |
| First batch | Open an iterator and fetch 256 token rows, excluding teardown and stream construction | latency |
| Cold first batch | Construct a fresh stream and fetch 256 token rows, excluding teardown | latency |
| Resume | Restore a halfway checkpoint, replay skipped batches and fetch the next shuffled batch, checking IDs outside timing | latency |
| Sequence windows | SQL groups 256 documents into 1,792 windows with 128 targets each and exports them to NumPy | targets/s |
| Workers | One shuffled, prefetched PyTorch epoch with 0, 2 or 4 workers after startup | rows/s |
| Training | 16 SGD updates of an embedding and linear next-token predictor on preloaded or streamed IDs | targets/s |
| Sustained training | All 256 full batches of the same model, excluding the three tail rows | targets/s |

After warmup, short and sustained runs process 524,288 and 8,388,608 targets per
iteration respectively. The streamed case starts a new iterator each time and
includes transfers, conversion and teardown. The resident case reuses the same
batches on device. Accelerators synchronize at the end of each timed iteration.
Throughput measures the complete training loop. Use a device profiler for utilization.

## Memory

```sh
mew run benchmarks/bench_training.py -k 'stream_tensor.*plain' --memory-profiler memray --profile-dir /tmp/ducky-profile
/usr/bin/time -l mew run benchmarks/bench_training.py -k 'stream_tensor.*plain'
```

Use `time -v` on Linux. Run one case per process. Memray shows allocation sites
and counts, including DuckDB's virtual address reservations. Use maximum resident
set size for physical memory. This includes fixture preparation and the interpreter.
Measure worker processes separately for multiprocessing cases.

## Taxi comparison

```sh
python benchmarks/run_vs_duckdb.py --taxi --rounds 5
python examples/taxi_ducky.py
python examples/taxi_duckdb.py
```

The first command opts into downloading January 2023 Yellow Taxi data if
absent from the examples cache. It alternates separate engine processes.
Timing starts after preparation and includes the shared chronological feature
query, conversion and synchronized JAX transfer. Training is excluded. The
two example commands also train and report validation errors. The model
assumes a known destination zone and excludes training trips still in progress
at the cutoff. Engine versions can differ, so this is an end-to-end comparison.

## Initial local observations

Apple M1 Pro, Python 3.15. Medians of three repetitions for training cases.
These figures are reference points for profiling, not CI thresholds.

| Case | Wall time |
|---|---:|
| Matrix | 15.35 ms |
| Tensor plain / shuffle / prefetch 2 / prefetch 4 | 28.20 / 39.14 / 31.18 / 30.54 ms |
| First batch / halfway resume | 15.21 / 30.81 ms |
| Sequence windows | 14.68 ms |
| Workers 0 / 2 / 4 | 49.19 / 85.74 / 73.34 ms |
| CPU training resident / streamed | 154.88 / 221.11 ms |
| Metal training resident / streamed | 90.22 / 174.40 ms |

A separate plain tensor run peaked at 246 MiB RSS. Five alternating taxi
rounds measured 88.80 ms for Ducky and 186.25 ms for duckdb-python.
Both examples reported 2,917,415 rows and a validation MAE of 7.5406 minutes.
Start with zero workers for these local shards. Measure prefetch with real
consumer work before tuning it.

## Streaming follow-up

Medians on the same M1 Pro. The loader baseline used three repetitions at
`b7a9e4b8`, followed by five after the changes. Training baselines are from
the initial measurements above. The isolated follow-up used five repetitions
on CPU and three on Metal.

| Case | Before | After |
|---|---:|---:|
| First batch on an existing stream | 16.00 ms | 5.60 ms |
| Cold first batch including construction | — | 16.04 ms |
| Matrix epoch | 14.97 ms | 4.54 ms |
| Tensor epoch | 28.52 ms | 15.77 ms |
| Tensor epoch with shuffle | 40.11 ms | 23.28 ms |
| Tensor epoch with prefetch 2 / 4 | 31.51 / 31.27 ms | 17.94 / 17.64 ms |
| Halfway resume on an existing stream | 31.92 ms | 20.07 ms |
| CPU training resident / streamed | 154.88 / 221.11 ms | 153.71 / 165.17 ms |
| Metal training resident / streamed | 90.22 / 174.40 ms | 90.84 / 109.14 ms |
| Sustained Metal resident / streamed | — | 1.38 / 1.56 s |

Reusing a stream amortizes database creation. Checkpoint restore still replays
the skipped batches. In a separate test, closing an iterator after letting its
prefetch queue fill took about 3 ms, down from 52 ms. This explains much of the
short-run improvement. Sustained Metal throughput reached 5.39 million targets/s
versus 6.07 million resident. A single plain tensor run peaked at 247 MiB RSS,
including setup. The SQL-only window case varied from 14.97 to 16.19 ms across
follow-up runs, compared with 15.62 ms before. It bypasses the stream code.

## Bindings and result ownership

[December 2026 measurements and profiling priorities](../notes/benchmark-pass.md)
cover the two engine versions, the stabilisation changes and the training loader.

Run the shared cases in separate processes so each binding loads its own
DuckDB. The runner pools rounds with `mew compare`. Nine additional Ducky
cases have no duckdb-python counterpart and are excluded from that comparison.

```sh
export PATH="$PWD/.venv/bin:$PATH"
python benchmarks/run_vs_duckdb.py --rounds 3
python benchmarks/run_vs_duckdb.py --rounds 2 -r 3 \
    -k 'bench_(select_(pl|arrow_reader|iter_batches)\[n=1000000\]|connect$)'
mew run benchmarks/bench_polars.py --random-interleaving --repetitions 5
```

The Polars cases check schema, shape and values before timing. Both paths
include the query. `result` uses `con.execute(query).pl()` and `direct` uses
`con.pl(query)`. The engine comparison also uses `con.pl(query)` for Ducky.

For an ownership comparison, keep the benchmark files fixed and switch only
the installed Ducky build. Use a fresh output name per revision and append
each round to that file. Alternate which revision runs first.

```sh
mew run benchmarks/bench_lifetime.py benchmarks/bench_engine.py \
    -k 'bench_(result|prepared_result|pending_result|chunk_view|execute_bound$|select_to_numpy\[n=1000000\]|select_iter_batches\[n=1000000\])' \
    --repetitions 2 --append -o /tmp/before.jsonl
mew run benchmarks/bench_engine.py -k 'bench_(connect$|select_pl\[n=1000000\])' \
    --repetitions 2 --append -o /tmp/before.jsonl
# Repeat both commands with the other build and /tmp/after.jsonl.
mew compare --metric real_time /tmp/before.jsonl /tmp/after.jsonl
```

The lifetime cases use a single DuckDB thread and a warm connection. Pending
results are driven synchronously to exclude event loop scheduling. The shared
engine cases use default thread settings.

## Tensor extraction and sequence windows

```sh
mew run benchmarks/bench_windows.py --random-interleaving --repetitions 5 -o /tmp/windows.jsonl
# Peak RSS in a fresh process for each case. Repeat three times.
for kind in tokens series; do
    for path in sql slices views packed; do
        python benchmarks/bench_windows.py "$kind" "$path"
    done
done
```

Use `-t extraction` or `-t windows` to isolate the suites. The standalone
command prints workload, path, output bytes and peak RSS in platform units
(bytes on macOS, KiB on Linux). See [method and results](../notes/windows.md).
