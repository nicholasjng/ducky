# Training data benchmarks

Run from the repository root with the dev and bench dependency groups installed.
The training suite generates temporary Parquet shards locally. No model or corpus download is required.

```sh
uv sync --group dev --group bench
export PATH="$PWD/.venv/bin:$PATH"
mew run benchmarks/bench_training.py -t training --repetitions 5 -o /tmp/training.jsonl
mew run benchmarks/bench_training.py -t workers --repetitions 5
mew run benchmarks/bench_training.py -t train_step --repetitions 5
DUCKY_BENCH_DEVICE=mps mew run benchmarks/bench_training.py -t train_step --repetitions 5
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
| Resume | Restore a halfway checkpoint, replay skipped batches and fetch the next shuffled batch, checking IDs outside timing | latency |
| Sequence windows | SQL groups 256 documents into 1,792 windows with 128 targets each and exports them to NumPy | targets/s |
| Workers | One shuffled, prefetched PyTorch epoch with 0, 2 or 4 workers after startup | rows/s |
| Training | 16 SGD updates of an embedding and linear next-token predictor on preloaded or streamed IDs | targets/s |

After warmup, training includes 524,288 targets per iteration. The streamed case starts a
new iterator each time and includes transfers, conversion and early teardown.
The resident case reuses the first 16 batches on device. Accelerators synchronize
at the end of each timed iteration. This measures a short training run with a
small model. Profile a full epoch before inferring sustained accelerator utilization.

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
