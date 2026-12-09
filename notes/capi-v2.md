# DuckDB C API v2

*Reviewed 2026-12-09 against DuckDB `0b977176`.*

DuckDB C API v2 is a redesigned C interface in `duckdb_v2.h`. Its version is
independent of the DuckDB engine version: a DuckDB 2.1 development build can
provide C API v1 and C API v2 at the same time. Ducky is migrating to v2: see
[Migration status](#migration-status).

## What v2 changes

V1 grew incrementally and mixes conventions: some calls return `duckdb_state`,
some return null handles, some attach errors to results, and strings may be
owned, borrowed, or null-terminated. Several public structures also retain
historical fields.

V2 applies one model across the API:

- Resources are opaque handles with explicit destroy functions.
- Calls return a categorized `DUCKDB_V2_ERROR` and can provide structured error
  information.
- Strings are length-delimited, so embedded NUL bytes are unambiguous.
- An environment owns database creation and shared file-conflict detection.
- Logical types, values, options, schemas, catalogs, functions, and filesystems
  use consistent handle and error conventions.

These changes mainly improve correctness, diagnostics, and maintainability.
They do not make vector or chunk access inherently faster.

## Stability

Every v2 function is unstable. DuckDB PR #27410 ("Mark C API v2 unstable",
2026-10-16) demoted the whole surface, which had been marked stable at v2.0.0,
because it is still being worked on. The `v2.0-cyanoptera` release branch
matches. Consumers must define `DUCKDB_V2_API_ALLOW_UNSTABLE=1` to see any
declaration, and the surface keeps changing: `duckdb_v2_str` parameters were
removed on 2026-11-05, and between `5c8008b4` and `6cbf0a37` a table function's
scan callbacks moved to a data source (70 functions renamed) and `names`
arrays became `const char *const *`. The header grew from 655 to 765 functions.
Between `6cbf0a37` and `f8ed17cc` no function ducky calls changed. A cast
function now wraps a scalar function (`cast_function_set_function`) instead of
having an exec callback of its own, and twelve functions were added.
`0b977176` adds virtual catalogs (`duckdb_v2_vcatalog_*`), which ducky does not
use, and changes nothing else.

Ducky statically links its pinned DuckDB revision, so it can compile against
the unstable surface, but each pin bump may break v2 code. V1 remains supported
and mature.

## Query and result ownership

A v2 result is an incremental cursor over one connection. `result_step` runs a
bounded unit of execution without blocking and reports `CHUNK`, `WAITING`,
`FINISHED`, or `CANCELLED`. `result_wait` blocks until a step can make progress,
and `result_fetch_chunk` and `result_drain` are blocking conveniences.
Cancellation is a status rather than an error. While a result is live, the
connection rejects another query with `DUCKDB_V2_ERROR_RESOURCE_IN_USE`.

A result of a SELECT always streams. A stream holds at most
`max_streaming_buffer_size` of rows the consumer has not taken and parks the
query's workers until the consumer steps, so a statement that keeps the source
order of its rows runs mostly on the consumer's thread. Statements without
rows are retained: they run to their end without a consumer. Reading a SELECT's result
to its end in parallel needs it retained, which
`patches/0011-capi-v2-result-retain.patch` adds as `result_retain`. See
[What ducky needs from v2](#what-ducky-needs-from-v2).

Actual concurrency requires separate connections, which `Connection.cursor()`
and `Pool` create (see [capi-gaps.md](capi-gaps.md)).

## Relevant additions for ducky

- **Arrow results.** `prepared_statement_execute_arrow` and
  `statement_execute_arrow` take a rows-per-batch limit and produce Arrow arrays
  through DuckDB's native Arrow result format. The result steps like a chunk
  result and converts to an `ArrowArrayStream` with
  `arrow_result_to_arrow_c_stream`. It replaced the v1 Arrow collector patch
  ducky carried.
- **Arrow importer and exporter.** An importer resolves a schema once and splits
  long arrays into chunks of a given batch size, carrying short remainders into
  the next array. It covers the windowing that `append_arrow` and the Arrow scan
  build on `patches/0007-capi-vector-reference-slice.patch`.
- **Table functions and data sources.** A table function binds the call, and
  a data source (`data_source_create`, `table_function_set_data_source`) holds
  the callbacks that scan: init, exec, progress, metrics, partition data and
  claim batch. A copy function scans with one too. An exec callback can report
  `BLOCKED` and add tasks (`data_source_exec_add_task`) that the scheduler runs
  before it is called again, which lets a scan read ahead without holding a
  worker. A claim batch callback hands work to threads one batch
  at a time, and `bind_set_order_preservation(NO_ORDER)` lets such a scan run in
  parallel into results, INSERT, and COPY, and a partition data callback keeps
  insertion order while running in parallel. A stats callback lets the
  optimizer prune scans and answer `min()` and `max()`, and a filter pushdown
  callback lets the function inspect and accept the query's predicates.
- **Table in-out functions.** `table_function_set_operator` makes a table
  function transform an input, its arguments or a table argument, chunk by
  chunk, with global and local state and a finalize callback. That is the shape
  of a Python function mapped over a query's rows in batches.
- **Instances and connections.** Environments, instances, and
  `connection_create` support one database shared by several connections.
  `instance_open_shared` returns a handle to the instance that already has a
  file open, which v1's instance cache did, so a `Database` owner needs no
  registry of its own. `connection_create_in_transaction` opens a connection
  inside a callback's transaction, for a bind callback that reads a table.
- **Collections as statement inputs.** `statement_add_collection` exposes a
  column data collection to one statement as a named common table expression,
  read again on every execution. Collections support parallel append and scan.
- **Type parsing.** `factory_create_type_from_text` parses SQL type text,
  including nested, enum, and catalog types, without the
  `SELECT CAST(NULL AS ...)` query ducky ran on a private connection.
- **Secrets, object cache, connection state.** Secrets can be created, looked
  up and given custom providers without SQL. An instance's object cache holds
  caller data under the buffer manager's memory limit. A connection state gets
  callbacks at query begin and end and at transaction begin, commit and
  rollback, and can write to the profile.
- **Smaller additions.** `connection_get_profiling_information` renders the
  profiler's own text, JSON, HTML or Mermaid output through a sink.
  `value_variant_to_value` reads a VARIANT back as a typed value. A table
  function declared `CONSISTENT_WITHIN_QUERY` lets the optimizer share
  identical scans. Typed query metrics (`connection_get_query_metrics`),
  a thread-safe progress snapshot (`connection_progress_get`), scalar functions
  whose return type depends on their arguments (a resolve types callback),
  `vector_cast` and `value_cast` with SQL `CAST` and `TRY_CAST` semantics,
  `context_interrupt_check` for a callback that runs long enough to need
  cancelling, argument monotonicity for scalar functions, which lets the
  optimizer turn a filter on the result into one on the argument,
  generated-column introspection (covered for v1 by
  `patches/0004-capi-column-is-generated.patch`), multi-file reader functions,
  and filesystem path helpers such as glob.

## What ducky needs from v2

Ordered by what each would gain ducky. Each names the workaround ducky uses
until then.

1. **An appender.** Row-at-a-time appends with `DEFAULT` handling, and appending
   chunks or Arrow arrays to a table. `statement_add_collection` with
   `INSERT ... SELECT` covers bulk columnar inserts only. The appender is
   ducky's last user of the v1 connection, and the reason the bridge
   (`patches/0010-capi-v2-v1-bridge.patch`) exists at all.
2. **Retaining a result.** A SELECT's result always streams: it holds at most
   `max_streaming_buffer_size` of rows the consumer has not taken and parks the
   workers until the consumer steps, so an order-preserving query runs mostly
   on the consumer's thread. A heavy projection over a table, read in full,
   takes 645 ms streamed and 173 ms retained on 8 threads.
   `patches/0011-capi-v2-result-retain.patch` adds `result_retain`. A flag on
   the execute functions would do as well.
3. **Arrow conversion outside callbacks.** An Arrow exporter needs a callback's
   context, so a chunk result cannot be converted to Arrow with v2.
   `patches/0014-capi-v2-connection-arrow-exporter.patch` adds
   `connection_create_arrow_exporter`, which takes the connection's settings
   instead. Lending out a connection's context would do as well, if the
   functions taking a context entered a transaction of their own.
4. **Profiling metrics with their text.** `connection_get_query_metrics` keeps
   only numeric metrics. Against v1's profiling info for the same query, it
   lacks the SQL text, each operator's own name (`SEQ_SCAN` under a
   `TABLE_SCAN` node) and its `extra_info`, which carries the table, the pushed
   filters, projections, aggregates and estimated cardinality: what a profile
   is read for. `patches/0012-capi-v2-query-metrics-text.patch` keeps them,
   as VARCHARs and a MAP.
5. **Taking a retained result's rows.** A step of a retained result copies its
   next chunk out of the collection holding the rows, into a chunk allocated
   for the step. Ducky steps every chunk before reading any, so the connection
   is free when `execute` returns, and so held the rows twice and copied them
   twice. `patches/0015-capi-v2-result-take-collection.patch` adds
   `result_take_collection`, which hands the collection over, and ducky scans it
   into chunks it owns with the existing collection scan. A fetch into a
   caller-owned chunk, as ducky's v1 patch did, would not help: the chunks are
   all needed before the first is read.
6. **A wake-up for asynchronous consumers.** `result_wait` blocks a thread, so
   an asyncio driver steps on a worker thread and hops back per tick. A callback
   or file descriptor signalled when a step can make progress would let the
   event loop step a result without a thread.
7. **Prepared-statement metadata.** A prepared statement does not report its
   parameter types or result schema, so a client binds it again with
   `statement_bind`: preparing a join took 563 µs with that second bind and
   451 µs without. `patches/0013-capi-v2-prepared-statement-metadata.patch`
   adds `prepared_statement_get_schema` and `prepared_statement_get_parameters`.
8. **Smaller ones.**
   - A vector reference to an offset and count of another vector, for
     zero-copy windows of a chunk. Ducky windows through the Arrow importer.
   - ~~Telling a table function's `count(*)` from a scan of its first
     column.~~ Upstream since `f8ed17cc`: a function that declares
     `DUCKDB_V2_TABLE_VIRTUAL_COLUMN_EMPTY` is asked for that column when the
     query reads none, and only sets the chunk's size. Ducky's Arrow scan
     declares it and counts the batches' rows.
   - Registering a filesystem without a C++ adapter.
   - A type id for SQLNULL. Only parsing `"NULL"` creates the type of an untyped
     NULL parameter, which takes the context lock and runs a transaction: about
     14 µs for each `None` bound. Ducky parses it once per process.
   - `value_get_ubigint` converts a query metric's DOUBLE duration, such as
     0.0003, to 0 without an error, so a caller that tries the integer getters
     first reads every timing as 0.

## Migration cost

A complete migration would touch nearly every binding subsystem:

- database and connection ownership
- prepared, pending, and streaming query execution
- result, chunk, vector, type, and value conversion
- Arrow import and export
- appenders, which v2 lacks, and Python UDF registration
- errors, progress, profiling, and extension loading
- the carried DuckDB patches

DuckDB exports both symbol families. With the bridge patch, subsystems move one
at a time on a database that v2 owns.

## Migration status

Ducky opens every database with `instance_open_shared` in one process-wide
environment and connects through v2. The bridge hands the v1 handles to
everything not yet migrated. Opening a file that the process already has open
returns the same instance, where v1 opened a second instance on it, and fails
only if the options differ. `Connection.cursor()` creates another connection
from the same instance handle, which a connection and its cursors share, since
v2 gives no instance back from a connection. Per-database state lives in the
instance's object cache (see [capi-gaps.md](capi-gaps.md)).

`Connection.arrow()` runs through `prepared_statement_execute_arrow` on the
cached statement of the query, with parameters converted to v2 values, retains
the result (patch 0011) and steps it to its end with the GIL released. A trivial
query takes 33 µs, as with v1's collector, and 10M rows of two columns take
28 ms.

The appender reads its target's columns through `connection_describe_table`,
which reports generated columns, and the Arrow scan is a v2 table function,
scanning with a data source, and a replacement scan. Each scan worker converts vector-size windows of the current
batch with its own Arrow importer, outside the scan's lock. Windows are Arrow
slices of the batch, so neither the importer nor `append_arrow`, which windows
long batches the same way for the v1 appender, needs a vector slice. Against
the v1 scan, string columns convert 3.4x faster and numeric scans match.
`count(*)` converts nothing: the scan declares the empty virtual column, which
DuckDB asks for when a query reads no column, and reports each batch's length.
Over 5M rows whose first column is a string, it takes 1.2 ms instead of 5.5.

v2 table functions let a prepared plan be reused, where v1 rebound on every
execution, so a plan keeps the Arrow schema it was bound with. A ducky
`PreparedStatement` therefore prepares again after any Arrow registration on its
connection, while SQL `PREPARE` reports the changed schema instead.

Python table functions, scalar UDFs, and aggregates are v2 functions. A table
function scans with a data source that has no user data, so its callbacks read
the function's. Their types parse
through the connection's factory, which resolves catalog types in its open
transaction and runs no query, so the private connection ducky parsed types on,
and the v1 database handle it needed, are gone. A table function writes each
chunk through cached data pointers, about 1.4x faster than through v1's
per-cell vector calls. V2 hands a scalar function its arguments unflattened, so
the NumPy trampoline flattens them. An Arrow UDF converts through an exporter
and importer that each worker creates once. Both match their v1 speed, as do
aggregates. A v2 aggregate's destroy callback is documented to run only on
states discarded without being finalized, but it is the engine's state
destructor, as v1's is, so it runs on every state.

Queries run through v2 prepared statements, cached per query text as before,
and `PreparedStatement` holds one too. A cached statement keeps the parameter types
its plan assumed, read from the prepared statement (patch 0013), and executions convert ints
and floats to them, so a plan is reused instead of bound again: a
parameterized INSERT takes 76 µs instead of 152. v2 binds each execution's
values afresh, so nothing carries over between executemany rows.
`PreparedStatement.columns` reports the schema the statement was prepared with,
as v1 did. A later schema change shows in its results.

A materialized result runs to its end with the GIL released, its result
retained (patch 0011), and then hands over its rows as a column data collection
(patch 0015). The `Result` scans it zero-copy into a chunk it reuses for the
conversions that copy rows out (NumPy, Arrow, rows) and copies the chunks it
hands to Python, flattening the constant and dictionary columns the collection
keeps compact. Retaining matters: a heavy projection over a table read in
full took 645 ms streamed and takes 173 ms retained, on 8 threads. A streaming
result runs as it is fetched, so runtime errors surface on fetch, as with v1.
Async queries step the same way: `execute_tasks` runs steps and waits in
`result_wait` while workers own the remaining tasks, replacing v1's pending
results and the sleep backoff. Interrupting is v2's `connection_interrupt`,
which a result reports as cancelled rather than failed. An async query takes its
statement from the connection's cache and returns it there, binds parameters to
the planned types and reaches the profile sink, as `execute()` does. `close()`
interrupts only while a query runs to its result: a streaming result that is
being read survives it.

Against v1, most reads of 10M rows are faster: `to_numpy` takes 20 ms
instead of 24, a streaming one 30 instead of 46, and
`Result.arrow` 20 instead of 21. Reading chunk by chunk takes 22 ms instead of
18.5, since every chunk handed to Python is copied out of the collection. Rows
are held once: 20M rows of two columns take 320 MB once the query has run,
where stepping them into chunks held 631. A trivial query takes 34 µs instead
of 30. Most of a query's time goes to waking DuckDB's workers for its few tasks
and waiting for them, as v1 also did.

Rows are still read through v1: the result's chunks and types reach the
existing conversions through the bridge. Arrow export converts the chunks with
an exporter created from the connection (patch 0014), which pins the
connection's Arrow settings when the stream is created. It matches v1's speed
and `Connection.arrow()`'s output.

`Connection.arrow_reader()` runs the same Arrow result without retaining it and
hands out its stream: DuckDB assembles each batch when the reader asks for it,
and no Python runs per batch. 1M rows in 2048-row batches take 1.7 ms, where
converting one chunk per batch on the reader's thread took 3.2. A batch has up
to `rows_per_batch` rows and may be shorter where a row group ends.

`Connection.progress()` reads `connection_progress_get`, the same snapshot
v1's `query_progress` reads.

Profiles come from `connection_get_query_metrics`, with the text metrics of
patch 0012, rendered into the tree v1's profiling info gave: an operator tree
and one node per metric group, keyed without the group, with v1's text for each
value. While a result streams, reading the profile fails instead of reporting
the previous query's.

Next candidates:

- Reading chunks and types through v2 vector views, which would retire the
  chunk and type bridge.

Patches 0008 and 0016 change the engine and apply to both APIs. Patch 0016
skips the default cast of a value that already has the target type: a list
value cast every element through a cast function set built for it, which was
two thirds of the time to bind a list of 100k integers (18.4 ms, 5.7 ms with
the patch).
