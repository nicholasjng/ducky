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

### Examples

[Train a tiny language model with Ducky](notes/language-model-plan.md) walks through
next-token prediction, TinyStories preparation and benchmarking four training data loaders.

[AirPassengers](examples/air_passengers.py) forecasts next month's demand and evaluates
a capacity decision with unequal shortage and surplus costs. Run
`python examples/air_passengers.py` with Ducky and NumPy installed. The data is bundled.
SQL computes lagged features before `to_numpy_folds` splits by target year, preserving
history across split boundaries. Each forecast uses actuals through the previous month.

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
