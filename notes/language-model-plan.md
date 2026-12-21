# Train a tiny language model with Ducky

**Question to answer** — Can Ducky feed a small decoder as fast as it consumes tokens, while letting you change the training data with SQL?

Start with one CPU batch. Finish with a reproducible TinyStories run and a timing table. The first experiment uses existing Ducky APIs. Keep a short lab log with the command, expected result, observed result and next question for each session.

## 1. See the training example by eye (15 minutes)

From the repository root, use the existing virtual environment. For a fresh checkout follow [DEVELOPMENT.md](../DEVELOPMENT.md). Read [prepare() in character_transformer.py](../examples/character_transformer.py#L53) and find where a token becomes a row, a window and an array. That example uses local Python source and JAX or MLX. We'll use PyTorch so the same loop can exercise four loaders.

Run this in your shell. Before running it, write down the two targets you expect for a context length of four.

```sh
.venv/bin/python - <<'PY'
import ducky
import torch

with ducky.connect() as con:
    con.execute("""
        CREATE TABLE windows AS
        WITH docs AS (SELECT [10,11,12,13,14,15,16,17,18,19] AS ids)
        SELECT i, ids[i:i+4]::INTEGER[5] AS tokens
        FROM docs, LATERAL range(1, len(ids)-3, 4) AS starts(i)
    """)
    stream = ducky.stream(
        "windows", con=con, fields={"ids": ducky.tensor("tokens", 5, dtype="i32")},
        batch_size=2, backend="torch", prefetch=0,
    )
    batches = list(stream)
    assert len(batches) == 1
    ids = batches[0]["ids"].long()
    x, y = ids[:, :-1], ids[:, 1:]
    print(x, y, sep="\n")
    assert sorted(y.tolist()) == [[11,12,13,14], [15,16,17,18]]
PY
```

- [ ] Explain why 14 appears in both windows and why 19 is missing. SQL slices include the upper bound. The range stop is exclusive. At stride four we need five tokens to teach four transitions. The last transition has no complete window.
- [ ] Change the last token from 19 to 99. The assertion should still pass. Append three more tokens and predict the new window before updating the test. Watch for a partial final batch.

## 2. Make windowing testable (one evening)

Create `examples/tiny_stories.py` and extract the query into a function. Keep the table name fixed and validate that the context length L is a positive integer before formatting SQL. For each story, use starts from `range(1, len(ids)-L+1, L)` and cast each slice to `INTEGER[L+1]`. Keep story ID, split and start alongside the array. Use those columns as an explicit ordering key whenever comparing outputs.

Write a plain Python oracle first. For each story, collect `ids[i:i+L+1]` for `i in range(0, len(ids)-L, L)`. Compare SQL results against it in `tests/test_lm_windows.py`. Include empty stories, lengths L, L+1, 2L and 2L+1, and two stories whose tails would form a complete window together.

- [ ] Run `.venv/bin/python -m pytest -q tests/test_lm_windows.py`. Expect exactly `max(0, (n-1)//L)` windows per story, with zero cross-story windows.
- [ ] Count predicted tokens as windows × L. Record how many transitions you discarded. If most stories disappear, shorten L before designing a packer.

## 3. Freeze a small corpus (one evening)

Use [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Start with 1,000 training stories and 100 validation stories. Pin the dataset revision and save the selected rows locally as two Parquet files. If using Hugging Face Datasets, start with `load_dataset("roneneldan/TinyStories", split="train", streaming=True, revision=revision).take(1000)` and repeat for validation. Save the original split and row ordinal. Keep large files outside version control.

1. Inspect five stories. Remove empty text, normalize line endings and deduplicate exact normalized text. Keep validation copies in preference to training copies. Record counts before and after each filter.
2. Start with UTF-8 bytes 0–255 and append EOS 256 per story. A byte is a token here. This keeps vocabulary construction out of the experiment. Batch the conversion once and persist `(story_id, split, ids INTEGER[])`. Never fit a future learned tokenizer on validation.
3. Build windows at L=128. Write separate train and validation files ordered by story ID and start. Parquet may return lists, so use `ducky.tensor("tokens", 129, dtype="i32")` to enforce the shape at read time. These files are already split. Omit the stream's split argument.
4. Save a manifest with revision, selection rule, tokenizer, EOS, L, row counts, file checksums and software versions.

- [ ] Check that joining training and validation on normalized text returns zero rows. Verify one window by decoding its bytes, handling EOS separately. A window boundary can split a UTF-8 character.
- [ ] Print the first batch's shape, dtype and token range. Expect (32, 129), int32 and values in [0, 256] for a full batch. Keep validation unshuffled.

## 4. Prove the model learns (one or two evenings)

Start with PyTorch on CPU, seed 42, batch size 32. Try two decoder blocks, four heads, width 128, learned positions, no dropout and a 257-way output. A simple implementation uses `TransformerEncoderLayer(batch_first=True)` with an explicit upper-triangular boolean mask above the diagonal. Add token and position embeddings before the blocks. Project each position to vocabulary logits.

1. Reuse the shift from step 1. Move IDs to the model's device as torch.long. Feed x only. Use `cross_entropy(logits.reshape(-1, 257), y.reshape(-1))`. Start with AdamW at 0.0003.
2. Change the last input token in evaluation mode. Earlier logits should agree within floating-point tolerance. If they change, inspect the causal mask.
3. Repeatedly train on the same small batch of four windows. Print loss every 20 updates. Uniform predictions give about 5.55 nats per byte token including EOS. Look for a substantial drop before scaling up.
4. Reset weights and optimizer. Train for a complete epoch. Evaluate under `model.eval()` and `torch.no_grad()`, then restore training mode. Aggregate summed loss divided by target count. Compare against a smoothed unigram model estimated from training targets only.

- [ ] Save the seed, training curve, validation loss, baseline loss and a 100-token sample from a fixed prompt. Investigate unexpectedly low validation loss by checking duplicate stories and the shift first.

## 5. Measure the data path (two evenings)

Read [the stream implementation](../src/ducky/_stream.py) and [its tests](../tests/test_stream.py). First time a training step repeatedly using a batch already on the device. That gives an approximate ceiling. Then replace only the batch source.

| Loader | First implementation |
|---|---|
| Ducky | One Parquet file, torch backend, prefetch 0, no shuffle |
| NumPy | Memory-map the same ordered int32 windows in a .npy file and slice batches |
| PyTorch | Map-style Dataset over the same windows, DataLoader with zero workers |
| Hugging Face | Local Arrow dataset formatted for torch, iterated in batches |

Verify equal window IDs and target counts before timing. If a reader doesn't guarantee order, enforce it for the correctness check and report sorting cost separately. Use the same dtype conversions, device transfers, batch size, last-batch policy and model checkpoint. For exact optimizer comparisons replay the same ordered batches.

Add `benchmarks/bench_lm.py` using [bench_engine.py](../benchmarks/bench_engine.py) as a mew example. Keep corpus preparation outside the timed loop. Give each measured iteration a fresh iterator over a fixed number of full batches. Run from the repository root with `.venv/bin/mew run benchmarks/bench_lm.py --repetitions 5`. Record the loader in the benchmark name. Use separate processes for peak memory and synchronize accelerator work at timing boundaries. Separate first pass from warm-cache runs.

| Loader | Prep seconds | First batch ms | Loader targets/s | Training targets/s | Peak RSS | Epoch seconds |
|---|---:|---:|---:|---:|---:|---:|
| Device-resident ceiling | — | — | — | | | — |
| Ducky | | | | | | |
| NumPy mmap | | | | | | |
| PyTorch | | | | | | |
| Hugging Face | | | | | | |

- [ ] Compute throughput as total predicted tokens divided by elapsed seconds. Time loader-only and full training separately. Use a device profiler for utilization if available. Throughput alone cannot tell you utilization.
- [ ] Try Ducky prefetch 0, 2 and 4, then bounded shuffle with `ducky.shuffle(64, seed=42)` and `set_epoch(epoch)`. Change one variable at a time. The shuffle buffer counts batches. With a DataLoader around a Ducky stream, set `batch_size=None` to avoid double batching.
- [ ] Pick a decision threshold in advance. For example, within 10% of the device-resident ceiling is enough for this workload. If all loaders are slow, inspect transfers and synchronization. If only Ducky is slow, isolate SQL scan, array conversion and batch assembly before editing C++.

## 6. Use SQL to run one experiment

Bucket stories by length, then compare natural sampling with a short-to-long curriculum. Match the optimizer steps and target-token budget. Keep validation fixed and report loss by length bucket. This tests whether changing data policy is easy and whether the model benefits.

Choose the next project based on evidence. High tail waste suggests packing within splits with EOS markers and an explicit policy on attention across documents. Slow tokenization suggests a batched tokenizer benchmark. Repeated window logic across this project and [AirPassengers](../examples/air_passengers.py) suggests a shared sequence API. Sketch that API after both use cases work.

## When you're stuck

Reduce to two stories, L=4, CPU, one thread and prefetch 0. Print rows at each boundary, starting with token IDs. Find the first place the actual output differs from the Python oracle. Read the corresponding test in the repo. For a stall, consume one batch without the model, then run one training step without the loader.

If you still need help, send a narrow question like this one.

> I'm on step 2. With L=4 and nine tokens I expect two windows. The Python oracle returns two and SQL returns one. Here's the query, input and output. Give me one hint about which boundary to inspect and let me make the fix.
