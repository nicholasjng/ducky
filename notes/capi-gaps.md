# DuckDB API gaps for data loading and wrangling

*Reviewed 2026-12-14 against DuckDB `07883fe6`.*

This note tracks additions that would materially improve ducky's data-wrangling
and ML data-loading workflows. It excludes extension-author APIs whose main use
would be reproducing DuckDB internals in Python.

## Shared databases and connection pools

**Done, without a `Database` class.** `connect()` opens through
`duckdb_v2_instance_open_shared`, so a second `connect()` on a file shares its
database when the options match, and `Connection.cursor()` opens another
connection to any database, in-memory ones included. Each connection has its
own transaction and statement cache, and runs queries while the others do.

What the database's functions and scans borrow, the registered callables and
the Arrow sources, lives in a state in the instance's object cache
(`duckdb_v2_object_cache_get_or_create`, pinned), where every connection to the
instance finds it. A registered Arrow object is therefore visible to all
connections of its database. v2 scopes a replacement scan to a connection, and
registers one for a whole instance only before any query binds, so every
connection registers its own.

The state owns each callable until DuckDB destroys the function that borrows
it, so replacing a scalar function frees the old callable. DuckDB keeps a plan
whose function was replaced, so every registration bumps a generation on the
state, and each connection's statement cache and each `PreparedStatement`
plans again when it changed. DuckDB refuses a second table function of a name,
so those are not replaced at all.

`Connection.pool(size)` returns a `Pool`: up to `size` cursors, opened when
first needed and lent to one borrower at a time, in the order of arrival.
Threads block for one, coroutines wait on a future of their own loop, so no
executor thread is held by a waiter. `Pool.execute()` and `Pool.aexecute()` run
one query on a borrowed connection, and `Pool.connection()` lends one for a
`with` or `async with` block. Queries on one pool share the database's worker
threads, so its size bounds admitted queries, not CPU threads.
`examples/grain_parquet_mlp.py` reads its shards through one.

**Still open:** `stream()` on a given connection still uses that connection, so
another statement on it closes the stream. Reading through a cursor would lift
that, but a cursor does not see the connection's temporary tables or its open
transaction. `aexecute()` on one connection still takes turns; concurrency
comes from the pool.

## Batch-producing table functions

**Available C API:** table-function bind, global and local initialization,
named parameters, projection selection, cardinality estimates, and maximum
worker counts.

The current Python table function consumes one generator row at a time, runs on
one thread, and disables projection pushdown. Add an Arrow or NumPy batch
producer with explicit global and per-worker state. It should receive the
projected columns, advertise cardinality when known, and allow independent
partitions to run in parallel. This reduces Python calls and avoids constructing
values for columns the query does not use.

C API v1 exposes projection pushdown but no filter pushdown. C API v2, which is
unstable (see [capi-v2.md](capi-v2.md)), has a filter pushdown callback, and
claim batch, order preservation, partition data, and stats callbacks that fit a
parallel batch producer. Filter pushdown would let Python data sources prune
files, row groups, or remote requests before producing batches.

As of `6cbf0a37` the scan callbacks live on a v2 data source. Its exec callback
can return `BLOCKED` with tasks for the scheduler, so a Python producer that
waits on I/O need not hold a DuckDB worker. Ducky does not use it yet: a
generator blocks its thread whatever the engine does, so it pays off only for a
producer that hands out something to wait on, such as a future per batch.

**Done for transforms.** `Connection.create_batch_function` registers a table
in-out function (`duckdb_v2_table_function_set_operator`): `FROM f((SELECT
...))` hands the callable the subquery's rows as RecordBatches, on several
threads, and takes back any number of rows of the declared columns. A simple
function maps 57M rows/s. An operator's callbacks get the operator's user data
and not the function's, so the function's context travels in the bind data.
The importer takes one array at a time, so a chunked result is combined first.
It has no end-of-input hook yet: v2 forbids a finalize callback when the table
argument is correlated, which registration cannot know.

## Parallel Arrow conversion

**Available C API:** Arrow schema and batch conversion plus custom table
functions.

The registered Arrow scan pulls batches lazily, re-streams reusable sources on
every execution, and refuses a second scan of a one-shot reader. Workers emit
zero-copy windows of the current batch in parallel, but a single worker pulls
and converts each batch while holding the scan's lock, so conversion does not
overlap with production or with other conversions.

Convert outside the lock, keeping a bounded number of batches in flight, so
wide or nested batches convert on several threads. A Python callable that opens
a fresh stream for each execution would also make generated or remote sources
rescannable without a reusable object. C API v2's claim batch callback and
Arrow importer fit this design.

## Structured types and nested values

**Available C API:** logical-type constructors and inspectors for LIST, ARRAY,
MAP, STRUCT, UNION, ENUM, and DECIMAL, nested `duckdb_value` constructors, and
`duckdb_bind_value`.

Ducky currently exposes schema types as strings and binds scalar Python values.
Introduce an immutable `LogicalType` tree and translate Python lists, tuples,
dictionaries, decimals, and UUIDs into typed `duckdb_value` objects. Structured
schema inspection would let loaders decide whether a column can use a dense
tensor, needs offsets and values, or should stay in Arrow. Nested parameter
binding would also remove SQL-literal workarounds for list and struct filters.

## Python-backed filesystems

**Done, through the v2 virtual file system** (`duckdb_v2_vfs_*`, unstable since
`07883fe6`). `Connection.register_filesystem(fs, protocols=None)` registers a
DuckDB file system for the prefixes `<protocol>://` whose callbacks call an
fsspec filesystem, so `read_parquet`, `read_csv`, globs and `COPY ... TO` on
those paths reach it. A protocol that is not the filesystem's own is an alias:
its paths reach fsspec under the filesystem's first protocol.

DuckDB calls from its worker threads, several at once on one file. Reads are
`cat_file(path, start, end)`, positional and without per-file Python state, so
they need no lock, and each callback takes the GIL only around its Python call
and copies the bytes without it. The glob callback reports each match's size,
modification time and version tag (ETag, generation), which DuckDB hands back
to the open: a glob over many shards costs one listing, not a lookup per file,
and the modification time or tag lets DuckDB cache a file's bytes across
queries. Without the glob callback DuckDB would never expand a pattern, so a
path without a wildcard is answered with itself, as written.

Writes go through `fs.open(path, "wb")`. The files report themselves as not
seekable, as object-store uploads are, so DuckDB writes them front to back, and
`close` publishes the file while `abort` calls the file's `discard()` where it
has one. Python's `FileNotFoundError` and `FileExistsError` reach DuckDB as the
IO codes it tells apart.

The registration lives as long as the database, as DuckDB keeps it, and the
database's state owns the filesystem until then, so every connection to the
database sees it. DuckDB keeps a name once registered, so a protocol registers
once per database; there is no unregistering.

**Still open:** a filesystem that cannot be read at an offset (`IS_SEEKABLE`
false for reads), sync and truncate, and therefore attaching a database file
through fsspec. DuckDB passes no context to file callbacks yet, so per-query
secrets cannot reach the filesystem. DuckDB's native `httpfs` remains the faster
path where it supports the protocol and credentials.

## Lower-priority C API surface

- `duckdb_extract_statements` and `duckdb_prepare_extracted_statement` would
  support SQL scripts and statement-by-statement results. Useful for tooling,
  but peripheral to loaders.
- `duckdb_appender_create_query` and `duckdb_append_value` could extend
  appender projections and nested rows. Arrow ingestion already covers the
  important columnar path, and `append_columns` uses
  `duckdb_appender_add_column` to give omitted columns their defaults.
- External task-state APIs could let caller-owned threads participate in
  DuckDB's scheduler. A connection pool and DuckDB's internal workers are a
  simpler first solution for Python training code.
- Custom copy functions, casts, configuration options, catalogs, and log
  storage mainly serve extension authors and do not justify public ducky APIs
  yet.

## Suggested order

1. ~~Add `Database`, multiple connections, and a bounded pool.~~ Done, as shared
   databases, `cursor()` and `Pool`.
2. Add batch-producing table functions and parallel Arrow conversion.
3. Expose structured logical types and nested parameter binding.
4. ~~Revisit filesystem registration after native extensions prove insufficient.~~
   Done, as `register_filesystem` for fsspec filesystems.
