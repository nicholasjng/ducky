# ducky

Small [nanobind](https://nanobind.readthedocs.io) bindings for
[DuckDB](https://duckdb.org), focused on data loading for machine learning.

`ducky` returns query results as Arrow, NumPy, PyTorch, JAX, or MLX arrays and
includes a dataset API for feature transforms and reproducible splits.

## Installation

`ducky` is not yet on PyPI. Install it with uv:

```toml
[project]
dependencies = ["ducky"]

[tool.uv.sources]
ducky = { git = "https://github.com/nicholasjunge/ducky" }
```

Run `uv sync`. See [DEVELOPMENT.md](DEVELOPMENT.md) to build the repository.

## Querying

```python
import ducky

con = ducky.connect()
con.execute("CREATE TABLE t (id INTEGER, name VARCHAR)")
con.execute("INSERT INTO t VALUES (1, 'a'), (2, 'b')")

rows = con.execute("SELECT * FROM t WHERE id = ?", [2]).fetchall()
arrays = con.sql("SELECT id FROM t").to_numpy()
table = con.sql("SELECT * FROM t").arrow()
frame = con.sql("SELECT * FROM t").df()
```

### Polars

With Polars installed, use `con.pl("SELECT * FROM t WHERE id > ?", [1])` to
collect one statement directly through the Arrow C stream interface. This
works without PyArrow and leaves the current result in place. To consume
the remaining rows of an existing result, use `result.pl()` or `con.pl()`.

With `lazy=True`, SQL still runs immediately. The returned Polars
`LazyFrame` defers subsequent Polars operations.

### SQL scripts

`execute()`, `sql()` and its alias `query()` accept several statements. DuckDB
parses the SQL, so semicolons in strings and comments are safe. Ducky drains
intermediate results. Parameters and `streaming=True` apply to the final statement.

```python
count = con.sql(
    """
    CREATE TEMP TABLE observations AS SELECT * FROM range(100) r(i);
    SELECT count(*) FROM observations WHERE i < $cutoff;
    """,
    parameters={"cutoff": 80},
).fetchitem()
assert count == 80
```

**Scripts are not automatically atomic.** Execution stops on error. Earlier
writes can already be committed, including when binding the final parameters
fails. For transactional writes, use the same connection throughout.

```python
con.execute("BEGIN")
try:
    con.execute("DELETE FROM observations WHERE i < 10; INSERT INTO observations VALUES (?)", [100])
    con.execute("COMMIT")
except Exception:
    con.execute("ROLLBACK")
    raise
```

Ducky parses one statement ahead to identify the final result. Run `LOAD`
separately when the next statement needs syntax from that extension.
`prepare()`, `executemany()` and direct `con.arrow()` calls take one statement.
To convert a script's final result, use `con.sql(script).arrow()`.

Async calls follow the same rules. The connection stays with one script
until its final result is ready or cancellation cleanup completes.

```python
async def count_before(con, cutoff):
    result = await con.asql(
        "CREATE OR REPLACE TEMP TABLE events AS FROM range(100) r(i); "
        "SELECT count(*) FROM events WHERE i < ?",
        parameters=[cutoff],
    )
    return result.fetchitem()
```

`await con.aexecute(script, params)` and `await pool.aexecute(script, params)`
also return the last result. Cancellation stops pending work. Earlier commits
remain in effect. For explicit transactions, borrow one connection and roll
back on failure or cancellation before returning it to the pool.

### Fixed-size arrays from Python

Table functions can yield lists, tuples or NumPy arrays for DuckDB `ARRAY`
columns. Each dimension must match its declared width. Use `None` for a
missing array or element.

```python
def samples():
    yield ([0.25, 0.75], (1, 2, 3))
    yield ([0.50, 0.50], (4, 5, 6))

con.create_table_function(
    "samples", samples, parameters=[], columns={"embedding": "FLOAT[2]", "tokens": "INTEGER[3]"}
)
batch = con.sql("FROM samples()").to_numpy()
assert batch["embedding"].shape == (2, 2)
```

For nested arrays the outermost dimension comes last in SQL. A `FLOAT[3][2]`
value has two rows of three floats. The generator converts elements one at a
time, so use a columnar source for large arrays already held in memory.

## Filesystems

`register_filesystem` serves an [fsspec](https://filesystem-spec.readthedocs.io)
filesystem's paths to SQL: reads, globs and `COPY ... TO` on its protocol go
through it, for every connection to the database. DuckDB reads byte ranges on
its own threads, and a glob's sizes and modification times spare each matched
file a lookup of its own.

Exclusive creation relies on the backend's `xb` guarantees. Updating an existing
file without truncation requires seekable `r+b` support. Unsupported modes fail
without falling back to truncation. Ducky rejects private-file requests because
fsspec has no portable way to guarantee owner-only permissions.

```python
import fsspec

con.register_filesystem(fsspec.filesystem("gcs"))
con.sql("SELECT count(*) FROM 'gcs://bucket/shards/*.parquet'")

# Under a name of your own, as an alias of the filesystem's protocol.
con.register_filesystem(fsspec.filesystem("memory"), protocols="scratch")
con.execute("COPY (SELECT 42 AS x) TO 'scratch://answer.parquet'")
```

Prefer DuckDB's `httpfs` for `s3://`, `gs://` and `https://` where it supports
your credentials: it reads without Python.

## Datasets

```python
ds = ducky.dataset(
    URL,
    columns={
        "age": ducky.feature("Age", standardize=True),
        "fare": ducky.feature("Fare", standardize=True),
    },
    target=ducky.target("Survived"),
    split=ducky.split(0.8, seed=0),
)

X_train, y_train = ds.train.tensors()
X_val, y_val = ds.val.tensors()
```

`ducky.category` encodes labels as integer codes. The categories come from
an ENUM's labels, or else from the train fold's sorted distinct values, unless
you pass them. NULLs and unseen values become -1.

```python
ds = ducky.dataset(URL, fields={"sex": ducky.category("Sex")})
ds.categories["sex"]  # ['female', 'male']
```

`ducky.split()` takes `group=` to keep rows with the same value in one fold and
`stratify=` to keep each value's share of rows in every fold:

```python
split = ducky.split({"train": 0.8, "val": 0.2}, group="PassengerId", stratify="Survived")
```

### Fit once and reuse

Fit on the training source before opening validation or serving data. The same
pipeline can load arrays and stream batches. It retains no training connection.

```python
import ducky

fitted = ducky.pipeline(
    fields={
        "X": ducky.matrix({
            "price": ducky.feature("price", standardize=True),
            "volume": ducky.feature("ln(1 + volume)", standardize=True),
        }),
        "market": ducky.category("market"),
        "y": ducky.vector("next_return"),
    }
).fit("train.parquet")

train = fitted.stream("train.parquet", batch_size=256, shuffle=ducky.shuffle(16))
validation = fitted.dataset("validation.parquet")["train"]
fitted.save("features.json")

loaded = ducky.load_pipeline("features.json")
inputs = loaded.stream("live.parquet", include=["X", "market"], batch_size=64)
```

With a single source, pass the same `split=` and stable `key=` to `fit` and
the subsequent read. Only the training fold contributes statistics and learned
categories. Without a split, each read returns the whole source under the
default fold name `train`. Any `drop_nulls` columns must exist on every source,
even when `include` omits a field.

- `fitted.statistics` maps each standardized field or `matrix__column` to its
  training mean and population standard deviation. Constant features use unit scale.
- `fitted.categories` gives labels in code order. Keep the same input types across
  sources. Labels match by DuckDB's text representation, even if ENUM order changes.
  NULL and unseen labels get code `-1`. Handle that code before indexing embeddings.
- JSON files contain SQL expressions and learned state. **Load only trusted files.**
  Saved categories must be strings, booleans or finite numbers. Cast other category
  expressions to `VARCHAR` before fitting if you plan to save them.

### Chronological splits and backtesting

Use the **target timestamp** for `order_by`. For a single evaluation, pass this
split to `dataset`, `stream` or `pipeline.fit` as `split=holdout`.

```python
holdout = ducky.temporal_split(
    order_by="ts", train_until="2024-01-01", val_until="2025-01-01", gap="1 day"
)
```

Training ends before January 1, 2024. Validation runs from January 2 through
December 31. Test starts January 2, 2025. Omit `val_until` to validate on all
remaining rows after the gap. Set `train_from` to bound the training history.
NULL times are excluded. Equal timestamps stay together. For reproducible
ordering within ties, pass a unique `key=` to the reader. Unshuffled reads
are chronological within each shard.

For repeated forecasts, fit a fresh pipeline at each cutoff. Here the table
`observations` has a timestamp `ts`, a known predictor `lag_1` and an outcome `y`.

```python
spec = ducky.pipeline(fields={
    "x": ducky.vector("lag_1", standardize=True),
    "y": ducky.vector("y"),
})
for window in ducky.walk_forward(
    order_by="ts", start="2023-01-01", stop="2025-01-01",
    train="365 days", validation="30 days", step="30 days",
):
    fitted = spec.fit("observations", split=window, con=con)
    rows = fitted.dataset("observations", split=window, con=con)
    train, val = rows["train"], rows["val"]
    # Fit your model on train and score it on val before advancing.
```

- Each range includes its start and excludes its end. Only windows ending
  by `stop` are yielded. Missing observations can still leave a fold empty.
- Training expands by default. Set `expanding=False` for a rolling window.
  The step defaults to the validation width. A shorter step repeats some targets.
- Use integer indices for calendar months. With dates or ISO timestamps,
  integers mean days. Durations also accept `timedelta` or whole weeks, days,
  hours, minutes or seconds as strings. Aware boundaries use UTC elapsed time.
- Compute causal lags in a table or view before splitting. A lag of one row
  assumes the previous outcome is available at prediction time. For a single
  forecast covering all 30 days, avoid lags that need outcomes from those days.

### Sequence windows

For a resident shard, order by sequence and position, then batch complete
windows. Use a unique position within each sequence. This example assumes a
training-only table with consecutive positions and non-null integer IDs.

```python
data = con.sql("SELECT doc, token FROM tokens ORDER BY doc, pos").to_numpy()
for batch in ducky.window_batches(
    data["token"], groups=data["doc"], length=129, stride=128, batch_size=256
):
    inputs, targets = batch[:, :-1], batch[:, 1:]
```

Each change in group restarts the stride. Adjacent windows share one token
so each next-token target appears once within the covered prefix. Short tails
are dropped and the last batch can be smaller. Batches own independent,
writable data. The source and group boundary index stay in memory.

For a series shaped `(time, features)`, use `length=65, stride=4` for 64
observations and a one-step target. Split by fold and break groups at time
gaps before windowing. Each call starts fresh, so arbitrary DuckDB chunk
boundaries can lose windows. Use complete sequences or carry tails explicitly.

See the [window benchmarks](notes/windows.md) for when to precompute arrays.

### Examples

[Train a tiny language model with Ducky](notes/language-model-plan.md) walks through
next-token prediction, TinyStories preparation and benchmarking four training data loaders.

[AirPassengers](examples/air_passengers.py) forecasts next month's demand and evaluates
a capacity decision with unequal shortage and surplus costs. Run
`python examples/air_passengers.py` with Ducky and NumPy installed. The data is bundled.
SQL computes lagged features before `to_numpy_folds` splits by target year, preserving
history across split boundaries. Each forecast uses actuals through the previous month.
The fixed regression trains through 1956 and reserves 1957–58 for capacity calibration.
The walk-forward regression starts with data through 1958 and refits monthly.
Their MAE comparison reflects both the extra history and the refitting schedule.

[Fitted forecast](examples/fitted_forecast.py) predicts those same 24 months from
December 1958 using only the calendar. It saves the preprocessing and model,
then opens a new connection and streams predictions without a target column.

The following examples run with `--backend jax` or `--backend mlx`.

| Example | Shows |
|---|---|
| [titanic_logistic.py](examples/titanic_logistic.py) | Logistic regression on a CSV file read over HTTP. |
| [tabular_mlp.py](examples/tabular_mlp.py) | An MLP on millions of generated rows, with features, standardization and a three-way split compiled into one query. |
| [ridge_pca.py](examples/ridge_pca.py) | Ridge regression and PCA, where DuckDB reduces the rows to a small matrix and projects them in SQL. |
| [character_transformer.py](examples/character_transformer.py) | A character-level transformer: tokenization and training windows in SQL, and nearest-neighbour search over embeddings stored as `FLOAT[d]`. |

For larger datasets, [AG News](examples/ag_news_bert.py) fine-tunes BERT from tokenized
Parquet shards and [Grain](examples/grain_parquet_mlp.py) schedules parallel shard reads
for a JAX MLP. The [taxi comparison](examples/run_taxi_vs_duckdb.py) holds out later
trips and assumes a known destination zone at pickup. See the [training benchmarks](benchmarks/README.md)
for repeatable loader timings.

## Streaming

`ducky.stream` reads one fold per epoch instead of holding it in memory, with
the same fields and splits as `ducky.dataset`. Fixed-size `ARRAY` columns such
as embeddings become `(n, *shape)` arrays through `ducky.tensor`.

```python
train = ducky.stream(
    "data/train/*.parquet",
    fields={"X": ducky.tensor("emb", 768), "y": ducky.vector("label", dtype="i64")},
    split=ducky.split(0.9, seed=0),
    key="id",
    batch_size=256,
    shuffle=ducky.shuffle(64),  # a 64-batch buffer, or ducky.shuffle("global")
    backend="torch",
)
loader = torch.utils.data.DataLoader(train, batch_size=None, num_workers=4)
for epoch in range(n_epochs):
    train.set_epoch(epoch)
    for batch in loader:
        ...
```

DataLoader workers and `torch.distributed` ranks each read their own share,
and ranks get equally many rows, so they take the same number of steps.
Reuse the same stream across epochs to amortize database startup. By default
each stream keeps a private DuckDB database alive until the stream is released.
Each iterator gets an independent cursor. Passing `con=` instead runs queries
on the supplied connection, so finish the iterator before reusing that connection.

With a `key`, rows keep their fold however the data is sharded, and a
multi-file Parquet source is sharded by file. `state_dict()` and
`load_state_dict()` resume an epoch part-way through.
