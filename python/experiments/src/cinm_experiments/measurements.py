"""Turn the raw per-iteration benchmark CSVs written by a bench_* binary
(scatter/gather/alloc/free/total/... one file per measurement type in an
output/ dir) into net compute+transfer time, matching the definition used
throughout the paper pipeline (paperplots/plot_best_configs.py): total
elapsed time minus alloc/free overhead, the median over iterations (see
_over_iterations)."""

from __future__ import annotations

from typing import Union
import functools
import pathlib

from math import isnan
import numpy as np
import pandas as pd

from .compile_run import RunResult


def _iter_col(df: pd.DataFrame) -> str:
    return "iter" if "iter" in df.columns else "iteration"


def _tables(
    output_dir: Union[pathlib.Path, RunResult],
) -> tuple[tuple[str, pd.DataFrame], ...]:
    """(csv type, frame) for every measurement CSV in output_dir, in the order
    the directory lists them, each frame with its iteration column named
    `iteration`.

    Every reader below asks for the same few files, and a caller computing
    several measurements of one run -- the assemble layer takes eight --
    would otherwise parse each of them once per measurement. The files are
    parsed once per version of the directory: the cache key is every file's
    name, mtime and size, so a run that rewrites its output is read afresh.
    The frames are shared between callers, so nothing here may modify one in
    place."""
    directory = _output_dir(output_dir)
    listing = tuple(
        (path.name, stat.st_mtime_ns, stat.st_size)
        for path in directory.glob("*.csv")
        for stat in [path.stat()]
    )
    return _parse_tables(str(directory), listing)


@functools.lru_cache(maxsize=64)
def _parse_tables(
    directory: str, listing: tuple[tuple[str, int, int], ...]
) -> tuple[tuple[str, pd.DataFrame], ...]:
    tables = []
    for name, _, _ in listing:
        df = pd.read_csv(pathlib.Path(directory, name))
        df = df.rename(columns={_iter_col(df): "iteration"})
        tables.append((_csv_type(pathlib.Path(name)), df))
    return tuple(tables)


def _iters(df: pd.DataFrame, drop_first: bool) -> pd.DataFrame:
    """One measurement table minus iteration 0 when `drop_first` asks for
    steady state. Under the runtime
    residency cache (UPMEM_RT_CACHE=1) the first inference pays the one-time
    alloc / program-load / static-scatter costs that later inferences keep
    resident, so steady-state numbers start at iteration 1 -- and a cost
    recorded ONLY in iteration 0 (a load onto a set that stays resident) is
    exactly what must drop to zero, so the drop is unconditional. A run with
    a single recorded iteration therefore has no steady state: its total
    comes back empty and net_time_ms reports None rather than passing the
    warmup off as the answer.

    A run over several processes (compile_run.run_config) marks each one's
    first iteration in a `warmup` column, and those are what is dropped."""
    if drop_first:
        if "warmup" in df.columns:
            df = df[df["warmup"] == 0]
        else:
            df = df[df["iteration"] > 0]
    return df


def _over_iterations(per_iteration: pd.Series) -> float:
    """The statistic every per-iteration series in this module is reduced
    by: the median.

    A run is six iterations, and about three launches, scatters or gathers
    in a thousand take several times longer than their siblings -- a cold
    first launch, a scatter that stalls -- by milliseconds, in any
    iteration, not only the first (over the bench sample, 222 of the 338
    such outliers were past iteration 0). Under a mean, one such call adds a sixth of its excess to the
    result, which on a 1 ms config is several times the config's own time and
    enough to move it across a ranking. The median of six ignores up to two.

    Medians do not add: the buckets of net_breakdown_ms are each the median of
    their own series, so they sum to the median net only approximately, and
    its `unaccounted` bucket, the difference, absorbs the gap. NaN for an
    empty series, as the mean was."""
    return float(per_iteration.median())


def _csv_type(path: pathlib.Path) -> str:
    return path.stem.rsplit("_", 1)[-1]


def _output_dir(obj: Union[pathlib.Path, RunResult]) -> pathlib.Path:
    if isinstance(obj, RunResult):
        return pathlib.Path(obj.output_dir)
    return pathlib.Path(obj)


def _amortizable_index(df: pd.DataFrame) -> pd.Index:
    """The rows of `df` a serving deployment would pay once rather than per
    inference.

    A row qualifies on two counts. Its `tag` must say the data it moves is the
    same on every inference -- `static:<id>`, written by the cnm -> upmem
    conversion, which is the last stage that can still see where the host
    value came from. And its id must appear exactly once in the iteration:
    a transfer inside a loop moves a different tile on every trip, so no
    single load-time transfer replaces it however static its source is. That
    second half cannot be read off the IR, which is why it is asked here.

    Rows with no tag are not amortizable: unattributed means unproven.
    """
    if "tag" not in df.columns:
        return df.index[[]]
    tag = df["tag"].astype("string")
    static = df[tag.notna() & tag.str.startswith("static:")]
    if static.empty:
        return df.index[[]]
    once = static.groupby(["iteration", "tag"])["tag"].transform("size") == 1
    return static.index[once.to_numpy()]


def amortizable_ns(df: pd.DataFrame) -> pd.Series:
    """Per-iteration nanoseconds in `df` that a serving deployment would pay
    once rather than per inference, keyed by iteration. See
    _amortizable_index for which rows those are."""
    rows = df.loc[_amortizable_index(df)]
    if rows.empty:
        return pd.Series(dtype=float)
    return rows.groupby("iteration")["elapsed_ns"].sum()


def net_time_ms(
    output_dir: Union[pathlib.Path, RunResult],
    *,
    discount_load: bool = True,
    discount_static_compact: bool = True,
    drop_first: bool = False,
) -> float | None:
    """Median net time in ms over all iterations recorded in output_dir, or
    None if no total.csv-type file is present.

    Alloc and free are always subtracted (harness overhead). DPU program
    load is subtracted by default -- the amortized convention this function
    has always implemented; the runtime used to time load inside alloc, and
    runs recorded since the split write a separate load.csv, so subtracting
    it here keeps old and new runs comparable. Pass discount_load=False for
    the whole-program (RQ4) analysis, where a load recurring per inference
    is exactly the cost being measured (the per-transfer amortizability
    rule: discounted only if once per workload lifetime).

    Repacks (cnm.compact_buffer, compact.csv) follow the same rule, which is
    why the runtime records them with a `kind`: a repack of a `cinm.static`
    operand happens once per workload lifetime and is subtracted, while one on
    a per-inference operand is a real recurring cost and is not. So do the
    transfers themselves: pinning a weight on the accelerator is the whole
    point of declaring it static, and a scatter of one is paid at load time
    rather than per inference (see amortizable_ns). Pass
    discount_static_compact=False to price the un-amortized case."""
    net = net_series_ms(
        output_dir,
        discount_load=discount_load,
        discount_static_compact=discount_static_compact,
        drop_first=drop_first,
    )
    if net is None:
        return None
    # Per iteration first, then the median: the net of one real iteration,
    # not a total and a set of deductions each taken from a different one.
    return _over_iterations(net["ms"])


def net_series_ms(
    output_dir: Union[pathlib.Path, RunResult],
    *,
    discount_load: bool = True,
    discount_static_compact: bool = True,
    drop_first: bool = False,
) -> pd.DataFrame | None:
    """net_time_ms's per-iteration values: one row per iteration with its
    `process` (0 for a single-process run) and the net `ms`, or None when
    there is no total.csv-type file. See net_time_ms for what is deducted."""
    total_df = None
    alloc_ns = pd.Series(dtype=float)
    free_ns = pd.Series(dtype=float)
    load_ns = pd.Series(dtype=float)
    static_ns: list[pd.Series] = []

    for t, df in _tables(output_dir):
        df = _iters(df, drop_first)
        if t == "total":
            total_df = df
        elif t == "alloc":
            alloc_ns = df.groupby("iteration")["elapsed_ns"].sum()
        elif t == "free":
            free_ns = df.groupby("iteration")["elapsed_ns"].sum()
        elif t == "load" and discount_load:
            load_ns = df.groupby("iteration")["elapsed_ns"].sum()
        elif t == "compact" and discount_static_compact and "kind" in df.columns:
            static = df[df["kind"] == "static"]
            static_ns.append(static.groupby("iteration")["elapsed_ns"].sum())
        elif t == "scatter" and discount_static_compact:
            static_ns.append(amortizable_ns(df))

    if total_df is None or total_df.empty:
        return None

    net = (
        total_df["elapsed_ns"]
        - total_df["iteration"].map(alloc_ns).fillna(0)
        - total_df["iteration"].map(free_ns).fillna(0)
        - total_df["iteration"].map(load_ns).fillna(0)
    )
    for series in static_ns:
        net = net - total_df["iteration"].map(series).fillna(0)
    return pd.DataFrame(
        {
            "iteration": total_df["iteration"].to_numpy(),
            "process": _process_of(total_df).to_numpy(),
            "ms": (net / 1e6).to_numpy(),
        }
    )


def _process_of(df: pd.DataFrame) -> pd.Series:
    """Each row's process, 0 throughout for a run of one process."""
    if "process" in df.columns:
        return df["process"]
    return pd.Series(0, index=df.index)


def _sum_time_ms(
    output_dir: Union[pathlib.Path, RunResult],
    csv_type: str,
    drop_first: bool = False,
) -> float | None:
    """Median per-iteration total time in ms spent in the given csv_type
    (summed over however many calls of that type happen within an
    iteration), or None if no matching csv-type file is present."""
    series = series_ms(output_dir, csv_type, drop_first=drop_first)
    if series is None:
        return None
    ms = _over_iterations(series["ms"])
    return None if isnan(ms) else ms


def series_ms(
    output_dir: Union[pathlib.Path, RunResult],
    csv_type: str,
    drop_first: bool = False,
) -> pd.DataFrame | None:
    """_sum_time_ms's per-iteration values: one row per iteration with its
    `process` and the `ms` spent in `csv_type` calls, or None if no such
    csv-type file is present."""
    for t, df in _tables(output_dir):
        if t != csv_type:
            continue
        df = _iters(df, drop_first).assign(process=lambda d: _process_of(d))
        grouped = df.groupby("iteration").agg(
            process=("process", "first"), ns=("elapsed_ns", "sum")
        )
        return pd.DataFrame(
            {
                "iteration": grouped.index.to_numpy(),
                "process": grouped["process"].to_numpy(),
                "ms": (grouped["ns"] / 1e6).to_numpy(),
            }
        )
    return None


def noise(series: pd.DataFrame | None) -> tuple[float, float, float]:
    """(within, between, se) for one measured series, all relative to its
    median.

    `within` is the median over processes of each one's coefficient of
    variation -- how much a call's time moves from one iteration to the next.
    `between` is the range of the processes' medians -- how much a whole run
    moves -- and NaN for a run of one process. Both describe the measurement;
    neither is the error of the number this run reports.

    That is `se`: the standard error of the median itself, bootstrapped over
    the samples (processes resampled whole, so a process's offset counts as
    one draw and not as three). It is what two configs have to differ by
    before the difference is the machine's and not the noise's: the error of
    a ratio of two of them is the two added in quadrature. NaN for a series
    too short to say."""
    if series is None or len(series) < 2:
        return float("nan"), float("nan"), float("nan")
    median = float(series["ms"].median())
    if not median:
        return float("nan"), float("nan"), float("nan")
    by_process = series.groupby("process")["ms"]
    cv = by_process.std() / by_process.mean()
    within = float(cv.median())
    medians = by_process.median()
    between = (
        float((medians.max() - medians.min()) / median)
        if len(medians) > 1
        else float("nan")
    )
    return within, between, _median_se(series) / median


def _median_se(series: pd.DataFrame, draws: int = 1000) -> float:
    """The standard error of `series`' median, by bootstrap. Processes are
    resampled whole and iterations within the processes drawn, which keeps
    the two scales of the noise (see noise): resampling all the samples
    together would treat a process's offset as independent of its own
    iterations and report an error too small by the offset's share."""
    groups = [g["ms"].to_numpy() for _, g in series.groupby("process")]
    rng = np.random.default_rng(0)  # a reported number does not move per run
    medians = np.empty(draws)
    for i in range(draws):
        picked = [groups[j] for j in rng.integers(len(groups), size=len(groups))]
        sample = np.concatenate([g[rng.integers(len(g), size=len(g))] for g in picked])
        medians[i] = np.median(sample)
    return float(medians.std())


def launch_time_ms(
    output_dir: Union[pathlib.Path, RunResult], drop_first: bool = False
) -> float | None:
    """Mean kernel-launch time in ms over all iterations recorded in
    output_dir, or None if no launch.csv-type file is present."""
    return _sum_time_ms(output_dir, "launch", drop_first=drop_first)


def scatter_time_ms(
    output_dir: Union[pathlib.Path, RunResult], drop_first: bool = False
) -> float | None:
    """Mean total host->DPU scatter time in ms per iteration, or None if no
    scatter.csv-type file is present."""
    return _sum_time_ms(output_dir, "scatter", drop_first=drop_first)


def gather_time_ms(
    output_dir: Union[pathlib.Path, RunResult], drop_first: bool = False
) -> float | None:
    """Mean total DPU->host gather time in ms per iteration, or None if no
    gather.csv-type file is present."""
    return _sum_time_ms(output_dir, "gather", drop_first=drop_first)


def copy_time_ms(
    output_dir: Union[pathlib.Path, RunResult], drop_first: bool = False
) -> float | None:
    """Mean total host-side memrefCopy time in ms per iteration (e.g. the
    strided repack copies feeding upmem.scatter buffers), or None if no
    copy.csv-type file is present."""
    return _sum_time_ms(output_dir, "copy", drop_first=drop_first)


def compact_time_ms(
    output_dir: Union[pathlib.Path, RunResult], drop_first: bool = False
) -> float | None:
    """Mean total cnm.compact_buffer repack time in ms per iteration, both
    kinds together, or None if no compact.csv-type file is present. Use
    net_breakdown_ms(by_kind=True) to see the amortizable and per-inference
    repacks apart."""
    return _sum_time_ms(output_dir, "compact", drop_first=drop_first)


def load_time_ms(
    output_dir: Union[pathlib.Path, RunResult], drop_first: bool = False
) -> float | None:
    """Mean total DPU program load time in ms per iteration, or None if no
    load.csv-type file is present (runs recorded before the alloc/load timer
    split have it folded into alloc.csv and there is no way to recover it)."""
    return _sum_time_ms(output_dir, "load", drop_first=drop_first)


def amortizable_time_ms(
    output_dir: Union[pathlib.Path, RunResult],
    csv_type: str,
    drop_first: bool = False,
) -> float:
    """Median per-iteration time in ms that amortizable_ns identifies in the
    given csv_type. 0.0 when there is nothing to amortize."""
    for t, df in _tables(output_dir):
        if t != csv_type:
            continue
        df = _iters(df, drop_first)
        series = amortizable_ns(df)
        if series.empty:
            return 0.0
        # Iterations with nothing amortizable contribute zero, not nothing:
        # reindexing over every iteration in the file keeps the statistic per
        # iteration rather than per iteration that happened to have one.
        iterations = df["iteration"].unique()
        return _over_iterations(series.reindex(iterations).fillna(0)) / 1e6
    return 0.0


def amortizable_bytes(df: pd.DataFrame) -> pd.Series:
    """Per-iteration bytes on the wire in `df` that a serving deployment would
    pay once rather than per inference, keyed by iteration. See
    _amortizable_index for which rows those are.

    What the transfer moves, not what the operand holds: a broadcast pushes
    `bytes_per_dpu` into every DPU of the set, and that replication is traffic
    the link actually carries, so it is counted once per DPU."""
    rows = df.loc[_amortizable_index(df)]
    if rows.empty:
        return pd.Series(dtype=float)
    wire = rows["bytes_per_dpu"] * rows["num_dpus"] * rows["num_blocks"]
    return wire.groupby(rows["iteration"]).sum()


def amortizable_transfer_bytes(
    output_dir: Union[pathlib.Path, RunResult], csv_type: str
) -> float:
    """Median per-iteration bytes that amortizable_bytes identifies in the
    given csv_type. 0.0 when there is nothing to amortize.

    The counterpart of amortizable_time_ms, and reduced the same way for the
    same reason, so that the two divide into a bandwidth."""
    for t, df in _tables(output_dir):
        if t != csv_type:
            continue
        series = amortizable_bytes(df)
        if series.empty:
            return 0.0
        iterations = df["iteration"].unique()
        return _over_iterations(series.reindex(iterations).fillna(0))
    return 0.0


def _charged_input_scatter(df: pd.DataFrame) -> pd.DataFrame:
    """The scatter rows of input operands that _amortizable_index leaves
    charged: what our convention prices but a harness that uploads every
    input before its timed region (ATiM's, PrIM's) does not. That includes
    the broadcast scalars: ATiM uploads GEVA's alpha and beta with A and B,
    and times no host-to-DPU transfer at all."""
    if "kind" not in df.columns:
        return df.iloc[0:0]
    inputs = df[df["kind"].isin(["array", "broadcast"])]
    return inputs.drop(index=_amortizable_index(df), errors="ignore")


def charged_input_scatter_ms(
    output_dir: Union[pathlib.Path, RunResult], drop_first: bool = False
) -> float:
    """Median per-iteration ms of _charged_input_scatter in scatter.csv, 0.0
    when every input scatter is already amortized. This is the term the
    assemble layer moves between the two timing conventions on the
    benchmarks where they disagree."""
    for t, df in _tables(output_dir):
        if t != "scatter":
            continue
        df = _iters(df, drop_first)
        rows = _charged_input_scatter(df)
        if rows.empty:
            return 0.0
        series = rows.groupby("iteration")["elapsed_ns"].sum()
        iterations = df["iteration"].unique()
        return _over_iterations(series.reindex(iterations).fillna(0)) / 1e6
    return 0.0


def charged_input_scatter_bytes(
    output_dir: Union[pathlib.Path, RunResult], drop_first: bool = False
) -> float:
    """Median per-iteration wire bytes of _charged_input_scatter in
    scatter.csv, counted like amortizable_bytes (per DPU reached), so the
    two compose into one excluded-bytes figure."""
    for t, df in _tables(output_dir):
        if t != "scatter":
            continue
        df = _iters(df, drop_first)
        rows = _charged_input_scatter(df)
        if rows.empty:
            return 0.0
        wire = rows["bytes_per_dpu"] * rows["num_dpus"] * rows["num_blocks"]
        series = wire.groupby(rows["iteration"]).sum()
        iterations = df["iteration"].unique()
        return _over_iterations(series.reindex(iterations).fillna(0))
    return 0.0


def kept_resident(output_dir: Union[pathlib.Path, RunResult]) -> bool:
    """Whether the run kept its DPU set across iterations -- benched under
    the runtime residency cache (UPMEM_RT_CACHE=1) -- read off its data: it
    allocated in its warm-up iterations only. Such a run's timed iterations
    are the steady state, and its one-time costs (alloc, load, the static
    transfers) appear in the warm-ups alone, so it is read with
    drop_first=True and its amortizable transfer with
    warmup_amortizable_ms."""
    for t, df in _tables(output_dir):
        if t != "alloc":
            continue
        if df.empty:
            return False
        if "warmup" in df.columns:
            return bool((df["warmup"] == 1).all())
        return bool((df["iteration"] == 0).all()) and _has_later_iterations(output_dir)
    return False


def _has_later_iterations(output_dir: Union[pathlib.Path, RunResult]) -> bool:
    for t, df in _tables(output_dir):
        if t == "total":
            return bool((df["iteration"] > 0).any())
    return False


def warmup_amortizable_ms(
    output_dir: Union[pathlib.Path, RunResult], csv_type: str
) -> float:
    """amortizable_time_ms for a run that kept its DPU set (kept_resident):
    the median over the iterations that made the amortizable transfer --
    each process's warm-up, the only call that paid it -- rather than over
    every iteration, most of which had nothing to move. 0.0 when there is
    nothing to amortize."""
    for t, df in _tables(output_dir):
        if t != csv_type:
            continue
        series = amortizable_ns(df)
        return 0.0 if series.empty else _over_iterations(series) / 1e6
    return 0.0


def warmup_amortizable_bytes(
    output_dir: Union[pathlib.Path, RunResult], csv_type: str
) -> float:
    """warmup_amortizable_ms's bytes, counted like amortizable_bytes."""
    for t, df in _tables(output_dir):
        if t != csv_type:
            continue
        series = amortizable_bytes(df)
        return 0.0 if series.empty else _over_iterations(series)
    return 0.0


def _sum_time_ms_by_kind(
    output_dir: Union[pathlib.Path, RunResult],
    csv_type: str,
    drop_amortizable: bool = False,
    drop_first: bool = False,
) -> dict[str, float]:
    """Like _sum_time_ms, but broken down per `kind` column value (e.g.
    "on_array"/"blocks" for scatter, see timers.h's `kind` parameter) instead
    of summed across all of them. Returns {} if no matching csv-type file is
    present, or if it predates the `kind` column.

    With drop_amortizable, the rows net_time_ms has already taken out of the
    total are left out here too, so the buckets still sum to net."""
    for t, df in _tables(output_dir):
        if t != csv_type:
            continue
        df = _iters(df, drop_first)
        if "kind" not in df.columns:
            return {}
        iterations = df["iteration"].unique()
        if drop_amortizable:
            df = df.drop(index=_amortizable_index(df))
        result = {}
        for kind, group in df.groupby("kind"):
            per_iter = group.groupby("iteration")["elapsed_ns"].sum()
            ns = _over_iterations(per_iter.reindex(iterations).fillna(0))
            if not isnan(ns):
                result[str(kind)] = ns / 1e6
        return result
    return {}


# The `kind` column now carries the transfer op's own mnemonic. Runs recorded
# before that alignment used "block"/"sg"/"bc"; map them onto the current
# names so old and new output plot the same way.
_LEGACY_KINDS = {
    "scatter:block": "scatter:on_array",
    "scatter:sg": "scatter:blocks",
    "scatter:bc": "scatter:broadcast",
}


# Fixed stacking/legend order for net_breakdown_ms -- keep display code (e.g.
# experiment.py's stacked bar chart) agreeing on category order and colors
# without recomputing it.
_NET_BREAKDOWN_CATEGORIES = [
    "scatter",  # also where scatter:on_array lands, see _canonical_kind
    "scatter:array",
    "scatter:blocks",
    "scatter:broadcast",
    "gather",
    "gather:array",
    "gather:blocks",
    "copy",
    "compact",  # flat form, when the run predates the compact `kind` column
    "compact:static",  # amortizable; discounted from net unless asked otherwise
    "compact:dyn",  # paid per inference, so never discounted
    "launch",
    "load",  # only present with count_load=True (RQ4's undiscounted view)
    "unaccounted",
]


def _canonical_kind(cat):
    cat = _LEGACY_KINDS.get(cat, cat)
    # The flat per-DPU scatter is the plain "scatter" of a run that wasn't
    # split by kind, so give it the same colour and slot: the two never
    # appear in one plot.
    return "scatter" if cat == "scatter:on_array" else cat


_COLOR_ORDER = [
    "scatter",
    "gather",
    "copy",
    "launch",
    "unaccounted",
    "scatter:array",
    "scatter:blocks",
    "scatter:broadcast",
    "gather:array",
    "gather:blocks",
    "load",
    "compact",
    "compact:static",
    "compact:dyn",
]


def _ix(order: list[str], cat) -> int:
    """Position of `cat` in `order`, or one past the end for a name not
    listed there. Unlisted names do occur by design -- both the per-kind
    breakdown buckets and predicted_bucket's fallback mint bucket names from
    data (a new transfer-op `kind`, an unmapped cost label), and landing in a
    shared last slot keeps them visible in a plot instead of raising."""
    cat = _canonical_kind(cat)
    return order.index(cat) if cat in order else len(order)


def net_breakdown_color_ix(cat):
    return _ix(_COLOR_ORDER, cat)


def net_breakdown_sort_ix(cat):
    return _ix(_NET_BREAKDOWN_CATEGORIES, cat)


def net_breakdown_ms(
    output_dir: Union[pathlib.Path, RunResult],
    by_kind: bool = False,
    count_load: bool = False,
    discount_static_compact: bool = True,
    drop_first: bool = False,
) -> dict[str, float] | None:
    """Split net_time_ms (total - alloc - free - load) into scatter/gather/
    copy/launch time plus whatever's left over as "unaccounted" -- host-side
    work that happens outside any instrumented runtime call (e.g. computation
    in the generated host loop nest). None if no total.csv-type file is
    present.

    If by_kind is True, the "scatter" and "gather" buckets are instead split
    into one "scatter:<kind>"/"gather:<kind>" entry per transfer op kind
    recorded in that CSV's `kind` column (e.g. "scatter:on_array",
    "scatter:blocks", "gather:array") -- note these dynamic keys aren't
    covered by NET_BREAKDOWN_CATEGORIES. Each side independently falls back
    to its single flat bucket if the recorded CSV predates the `kind` column.
    These are the same bucket names PREDICTED_TO_MEASURED maps the cost
    model's predicted categories onto, so predicted_breakdown_ms' output can
    be compared against this one bucket by bucket.

    If count_load is True, program load is NOT discounted from net and
    appears as its own "load" bucket -- the whole-program (RQ4) view, where
    a load recurring per inference is exactly the cost under study.
    """
    net = net_time_ms(
        output_dir,
        discount_load=not count_load,
        discount_static_compact=discount_static_compact,
        drop_first=drop_first,
    )
    if net is None:
        return None
    scatter = scatter_time_ms(output_dir, drop_first=drop_first) or 0.0
    if discount_static_compact:
        # Already out of net, so it has to be out of the bucket too.
        scatter -= amortizable_time_ms(output_dir, "scatter", drop_first=drop_first)
    gather = gather_time_ms(output_dir, drop_first=drop_first) or 0.0
    copy = copy_time_ms(output_dir, drop_first=drop_first) or 0.0
    launch = launch_time_ms(output_dir, drop_first=drop_first) or 0.0
    load = (
        (load_time_ms(output_dir, drop_first=drop_first) or 0.0) if count_load else 0.0
    )
    extra = {"load": load} if count_load else {}

    # Only the repacks net_time_ms left in are shown, so the buckets keep
    # summing to net: with the default discount that is the per-inference ones,
    # and the amortizable ones are already out of the total.
    compacts = _sum_time_ms_by_kind(output_dir, "compact", drop_first=drop_first)
    if not compacts:
        flat = compact_time_ms(output_dir, drop_first=drop_first)
        compacts = {"": flat} if flat else {}
    if discount_static_compact:
        compacts.pop("static", None)
    compact_buckets = {
        (f"compact:{kind}" if kind else "compact"): t for kind, t in compacts.items()
    }

    transfers = {"scatter": scatter, "gather": gather}
    if by_kind:
        # Each direction falls back to its own flat bucket independently: a
        # run may well record kinds for scatter but not gather (gather.csv
        # grew the column at the same time, but old output/ dirs get mixed
        # with new ones when only part of a sweep is re-run).
        for direction in ("scatter", "gather"):
            by_k = _sum_time_ms_by_kind(
                output_dir,
                direction,
                drop_amortizable=discount_static_compact,
                drop_first=drop_first,
            )
            if by_k:
                del transfers[direction]
                transfers.update({f"{direction}:{k}": t for k, t in by_k.items()})

    unaccounted = (
        net
        - sum(transfers.values())
        - sum(compact_buckets.values())
        - copy
        - launch
        - load
    )
    return {
        **transfers,
        "copy": copy,
        **compact_buckets,
        "launch": launch,
        **extra,
        "unaccounted": unaccounted,
    }


# Maps a predicted (category, cost_label) pair from aggregate.
# aggregate_predicted_costs' ir/cost.csv rows onto the net_breakdown_ms
# bucket it should be compared against. "cpu"/"other" (host-side work outside
# any instrumented UPMEM runtime call) maps to "unaccounted" rather than
# "copy" -- copy is specifically the strided host-side memrefCopy repacks
# feeding upmem.scatter, which the cost model doesn't currently break out as
# its own predicted category, so there's no predicted counterpart to compare
# it against yet. Falls back to the bare category name for any (category,
# label) pair not listed here, so a new/renamed label doesn't silently
# vanish from aggregation -- it just lands in its own bucket instead of
# being merged into an existing one.
#
# The three "transfer" cost_labels (scatter/scatter_blocks/broadcast -- see
# UpmemOpCountSimulator.cpp's upmem::ScatterOnArrayOp / ScatterBlocksOp /
# BroadcastOp cases) map onto the same
# "scatter:on_array"/"scatter:blocks"/"scatter:broadcast" buckets
# net_breakdown_ms(by_kind=True) already splits the *measured* side into
# (scatter.csv's `kind` column) -- keep both sides on the same three buckets
# rather than merging them back into one "scatter" bucket, so a kernel that
# measures scatter:blocks but predicts scatter:on_array (or vice versa) shows
# up as an error instead of silently cancelling out -- or, before this mapping
# existed, instead of scatter_blocks/broadcast predictions falling through to
# the unlisted "transfer" bucket (not in _BUCKET_ORDER) and vanishing from the
# comparison entirely.
#
# The `kind` values match the op mnemonics; runs recorded before that
# alignment used "block"/"sg"/"bc" and land in their own buckets.
PREDICTED_TO_MEASURED = {
    ("kernel", "kernel"): "launch",
    ("kernel", "launchOverhead"): "launch",
    ("transfer", "array"): "scatter:array",
    ("transfer", "blocks"): "scatter:blocks",
    ("transfer", "broadcast"): "scatter:broadcast",
    ("transfer_back", "array"): "gather:array",
    ("transfer_back", "blocks"): "gather:blocks",
    ("cpu", "other"): "unaccounted",
    # The runtime times cnm.expand_buffer in compact.csv, with the kind of a
    # per-inference repack: it writes a gathered result, so it is never static.
    ("cpu", "expand"): "compact:dyn",
}


def predicted_bucket(category: str, cost_label: str) -> str:
    """The net_breakdown_ms bucket a predicted (category, cost_label) pair
    (as found in aggregate.aggregate_predicted_costs' output) should be
    compared against -- see PREDICTED_TO_MEASURED."""
    return PREDICTED_TO_MEASURED.get((category, cost_label), category)


def predicted_breakdown_ms(cost_csv: pathlib.Path) -> dict[str, float] | None:
    """The cost model's per-op prediction (ir/cost.csv, written during
    compile by --upmem-annotate-costs) folded onto net_breakdown_ms's
    buckets via predicted_bucket, so the two can be compared bucket by
    bucket. None if the file doesn't exist (e.g. a compile predating
    cost.csv, or a lowering that emits no per-op breakdown)."""
    cost_csv = pathlib.Path(cost_csv)
    if not cost_csv.exists():
        return None
    df = pd.read_csv(cost_csv)
    result: dict[str, float] = {}
    # Summed over blocks: a cost.csv has one row per (block, category, label)
    # and the measured side has no notion of blocks to split them by. Rows
    # flagged `excluded` are summed like the rest: they predict a transfer
    # that runs, which is what breakdown_comparison scores against (it reads
    # the undiscounted measured side for the same reason).
    for (category, cost_label), group in df.groupby(["category", "label"]):
        bucket = predicted_bucket(str(category), str(cost_label))
        result[bucket] = result.get(bucket, 0.0) + float(group["cost_ms"].sum())
    return result


def breakdown_comparison(
    output_dir: Union[pathlib.Path, RunResult], cost_csv: pathlib.Path
) -> pd.DataFrame | None:
    """One row per breakdown bucket with predicted_ms (from cost_csv, folded
    by predicted_breakdown_ms), measured_ms (from net_breakdown_ms(
    by_kind=True)) and rel_error -- the signed relative error
    (predicted - measured) / measured, so over-prediction is positive.

    Buckets present on only one side are kept with 0.0 on the other, since a
    prediction with no measured counterpart (or vice versa) is exactly the
    kind of mismatch this comparison is meant to surface -- but their
    rel_error is NaN where measured_ms is 0, there being nothing to be
    relative to. Rows are in net_breakdown_sort_ix order. None if either side
    is missing entirely.

    The measured side is the undiscounted one. The cost model predicts what
    the program executes, so that is what its accuracy has to be judged
    against; amortizing a weight transfer is a statement about how often a
    deployment pays it, not about whether it happened. Comparing against the
    amortized view would score the model on transfers that were deliberately
    subtracted from it."""
    measured = net_breakdown_ms(output_dir, by_kind=True, discount_static_compact=False)
    predicted = predicted_breakdown_ms(cost_csv)
    if measured is None or predicted is None:
        return None
    rows = []
    buckets = sorted(
        set(measured) | set(predicted), key=lambda b: (net_breakdown_sort_ix(b), b)
    )
    for bucket in buckets:
        m = measured.get(bucket, 0.0)
        p = predicted.get(bucket, 0.0)
        rows.append(
            {
                "bucket": bucket,
                "predicted_ms": p,
                "measured_ms": m,
                "rel_error": (p - m) / m if m else float("nan"),
            }
        )
    return pd.DataFrame(
        rows, columns=["bucket", "predicted_ms", "measured_ms", "rel_error"]
    )


def results_to_frame(results: list[RunResult]) -> pd.DataFrame:
    """Turn a list of compile_run.RunResult into a DataFrame with one row per
    successfully-run config: fn_name, label, every config param, net_time_ms."""
    rows = []
    for res in results:
        if not res.ok:
            continue
        t = net_time_ms(res.output_dir)
        if t is None:
            continue
        cfg = res.compiled.config
        rows.append(
            {"fn_name": cfg.fn_name, "label": cfg.label, **cfg.params, "net_time_ms": t}
        )
    if not rows:
        # pd.DataFrame([]) has no columns at all, since there are no rows to
        # infer them from -- guarantee the fixed columns so callers can rely
        # on e.g. df["fn_name"] / df.drop(columns=["label"]) even when every
        # run in `results` failed or was never attempted.
        return pd.DataFrame(columns=["fn_name", "label", "net_time_ms"])
    return pd.DataFrame(rows)
