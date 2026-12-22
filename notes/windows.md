# Tensor extraction and sequence windows

On an M1 Pro, Python 3.15.3, NumPy 2.5.5 and mew-bench 0.5.0, these are
median wall times over five randomly interleaved repetitions per case.
[Reproduction commands](../benchmarks/README.md#tensor-extraction-and-sequence-windows).

## Extraction

A materialized query reads 32,768 rows of FLOAT[129]. The sparse case has
one null at index 63 every 97th row. Each path checks identical values
and NaN positions before timing. Times include the scan and NumPy export.

| Path | Before (facdfb99) | After |
|---|---:|---:|
| Dense, to_numpy | 2.33 ms | 2.20 ms |
| Dense, fetch_numpy_chunk(True) | 4.41 ms | 4.36 ms |
| Sparse, to_numpy | 9.85 ms | 5.60 ms |
| Sparse, fetch_numpy_chunk(True) | 20.91 ms | 16.74 ms |

Known-size results already copy contiguous leaf data once per chunk into
the destination. Skipping fully valid 64-bit words cut sparse export time
by 43% and 20%. Dense cases serve as controls. Small changes there may be
noise. Chunk ownership and conversion still warrant profiling for wide
nullable arrays. Raw chunk views do not fill nulls.

## Building complete windows

Each sequence has 1,024 ordered observations. Tokens use 256 documents,
129 int32 IDs and stride 128 (1,792 windows). Series use 32 groups, four
float32 features, length 65 and stride 4 (7,680 windows). All paths yield
the same ordered, contiguous batches of up to 256, verified against explicit
slices. Input tables are in memory. No accelerator transfer or training is timed.

| Method | Tokens | Series | Token peak RSS | Series peak RSS |
|---|---:|---:|---:|---:|
| SQL rolling list | 46.00 ms | 41.07 ms | 176 MiB | 265 MiB |
| SQL list per group and slices | 5.55 ms | 52.24 ms | 108 MiB | 140 MiB |
| Ordered query and window_batches | 3.05 ms | 1.96 ms | 92 MiB | 79 MiB |
| Read precomputed fixed arrays | 0.208 ms | 1.22 ms | 110 MiB | 150 MiB |

Precomputed timings exclude building the table. Peak RSS includes setup,
including precomputation, plus one pass in a fresh process (median of three).
It measures the whole process. The series output alone is 7.62 MiB versus
0.50 MiB of raw features. Batch generation limits this expansion to the
current batch while retaining the source and indexing data.

## Transformer spike

Split by document before tokenization and fit any vocabulary on training
documents only. Start with ordered IDs and window_batches to explore context
sizes. Once fixed, cache INTEGER[context + 1] rows per shard for repeated
epochs. Keep document IDs and starts for split audits and deterministic
ordering. Measure discarded tails, especially for short documents. A document
shorter than context + 1 contributes nothing under this policy.

Transfer each complete batch once, then slice inputs and shifted targets on
device. Compare architectures with the same tokenizer, held-out documents
and target-token budget. Record validation loss, actual target tokens per
second, time waiting for data and peak device memory. For a pretrained base,
use its tokenizer and special-token conventions. Rebenchmark at the chosen
context size and with real storage before committing to the cache layout.
