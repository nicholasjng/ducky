# Binding audit

Reviewed the working tree including the pending filesystem changes, using the existing Python 3.15 environment. DuckDB submodule at the repository pin. No clean rebuild. The full pytest run passed outside the sandbox (616 passed, 1 skipped) after MLX aborted on import in the sandbox.

## High priority

1. **A stale pending result cancels unrelated work.** Reproduced. In `src/cpp/pending.cpp:93`, drain interrupts before checking ownership. The C API targets the connection's active query (`duckdb_v2.h:1741`). The check in cancel_locked comes too late. Synchronize cancellation with handoff of the active execution, allowing interruption during a tick. Test repeated drain and concurrent materialization too.

   ```python
   import ducky
   c = ducky.connect()
   old = c.make_pending("select 1")
   old.materialize().fetchone()
   new = c.make_pending("select sum(i) from range(10000000) t(i)")
   old.drain()
   new.materialize().fetchone()  # raises "query interrupted"
   ```

2. **File open can destroy existing contents.** Source review. In `src/cpp/filesystem.cpp:276–321`, WRITE, CREATE and CREATE_NEW all lead to wb unless appending (`src/ducky/_filesystem.py`, open_write). Only CREATE_NEW requests truncation in duckdb_v2.h. WRITE alone can also create a missing file. Exclusive creation checks info then opens separately, so a competing creator can be overwritten. Preserve the flags, use atomic exclusive creation when supported and reject incompatible operations before opening. Test with preexisting sentinel bytes and concurrent creators.

3. **Python writers can retain a borrowed DuckDB buffer.** Source review. In `src/cpp/filesystem.cpp:432–437`, releasing the original memoryview cannot invalidate a slice retained by write(), and exceptions skip release. A buffering writer could later read reused or freed memory. Pass owned bytes or provide an owner that keeps the storage stable. Test a writer that queues view slices across calls.

4. **Nested parameters have no recursion guard.** Source review. In `src/cpp/parameters.cpp:393,417,484–500`, a list containing itself or a dict referring to itself recurses through convert without a base case. Custom tolist() can do the same. Native stack exhaustion can terminate Python. Guard recursive conversions with a depth limit and active-path cycle detection. Allow shared siblings. Test in an isolated process.

## Correctness and scaling

5. **NumPy fold output silently drops columns.** Reproduced. In `src/cpp/result_numpy.cpp:326–330,425–439`, matrix names can collide with ungrouped columns. The following returns only the matrix of y values under x, losing 10 and 11. Validate final output keys before consuming rows.

   ```python
   c.sql("select i as k, i+10 as x, i as y from range(2) t(i)").to_numpy_folds(
       "k", [0, 2], {"x": ["y"]}
   )
   ```

6. **Decimal conversion expands before validating width.** Reproduced with `Decimal("1e5000")` bound to SELECT ?. Python's integer digit limit fires before the intended precision error. At `src/cpp/parameters.cpp:106–118`, memory grows with the exponent even for a tiny input. Compute width and scale first, special-case zero and reject widths above 38 before padding or parsing.

7. **TIME WITH TIME ZONE silently changes fractional offsets.** Reproduced. Binding a datetime.time with a UTC offset of −1 microsecond returns an offset of −1 second. `src/cpp/parameters.cpp:373` ignores normalized timedelta microseconds. Reject offsets that DuckDB cannot represent exactly. Test both signs.

8. **Fold routing scales with rows times folds.** Source review. `src/cpp/result_numpy.cpp:360–380` scans every interval for each key in the worst case, then scans every fold per output per chunk. Bounds are only checked for length, so overlapping ranges silently take the first match. Validate monotonic bounds and benchmark binary search for larger fold counts. Track touched folds for sparse chunks. Include 2, 32 and 1024 folds with uniform and skewed keys.

## Profiling queue

Apple M1 Pro, duckdb-python 2.0.1 against ducky reporting DuckDB v2.1.0-dev0. These are end-to-end comparisons across engine versions. The initial 47-case mew screen used one sample per side and overlapped pytest. Repeated all three potentially slower families in five alternating rounds. The beginning of the repeat also overlapped pytest. Recheck on an idle machine before attributing differences to binding code.

| Case | DuckDB baseline | Ducky change | Follow-up |
| --- | ---: | ---: | --- |
| Polars, 1M rows | 1.18 ms | +49.4% | Profile first. Split query execution, Arrow export and Polars construction. Compare execute().pl() with the baseline's sql().pl(). Ducky was faster at 10k and 100k. |
| Connect | 8.33 ms | +9.1% | Lower priority. Separate instance setup and connection initialization. |
| Batch iteration, 1M rows | 2.28 ms | −5.9% | No significant difference. Ducky yields NumPy and the baseline yields Arrow. |

Run from the repository root with the benchmarking extra installed.

```sh
export PATH="$PWD/.venv/bin:$PATH"
python benchmarks/run_vs_duckdb.py
python benchmarks/run_vs_duckdb.py --rounds 5 -k 'bench_connect|bench_select_pl|bench_select_iter_batches'
```
