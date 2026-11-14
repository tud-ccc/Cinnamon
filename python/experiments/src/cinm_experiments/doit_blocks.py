"""Reusable doit building blocks for compile-and-bench pipelines.

Factored out of cinm1comparison/dodo.py so that every experiment dodo (the
CINM1 comparison, the paper evaluation -- both in the artifact repository) drives
the same compile/bench/retry machinery instead of copying it. This module
holds the pieces that are the same whatever the experiment measures:

- MeasureRoots: the on-disk layout of one compile+run campaign, keyed by a
  (system, fn_name, label) config identity (compile_run.Config).
- compile_one / compile_best: fallible-per-config compile actions.
- bench_one_config: the always-touch-the-marker hardware bench action.
- clear_failed_compiles / clear_failed_bench: the retry-task actions.

The dodo keeps what is experiment-specific: which configs exist, in which
order they bench, and what is compared/plotted afterwards. Everything here
communicates through files on disk (markers, output dirs), matching how
doit connects stages.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import os
import pathlib
import shutil

from . import compile_run, measurements, pools


# ── on-disk layout ───────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class MeasureRoots:
    """Where one campaign's compiles and runs live. Everything below is
    derived from a config's (system, fn_name, label) identity -- never from
    its params/lower, which may not be known when paths are needed (doit
    wires tasks by file, and a task's targets must be known at creation).

    cinm1comparison instantiates one of these per prim
    (data/<prim>/compiled, data/<prim>/run); the evaluation pipeline one per
    (benchmark, stack). The layout below the two roots is fixed:
      compile_root/<system>/<fn_name>/<label>/{config.csv,lowered.mlir,bin/,compile.done}
      run_root/<system>/<fn_name>/<label>/{output/,bench.done}
    """

    compile_root: pathlib.Path
    run_root: pathlib.Path

    # compile side
    def config_dir(self, system: str, fn_name: str, label: str) -> pathlib.Path:
        return self.compile_root / system / fn_name / label

    def compile_marker(self, system: str, fn_name: str, label: str) -> pathlib.Path:
        return self.config_dir(system, fn_name, label) / "compile.done"

    def bench_bin(self, system: str, fn_name: str, label: str) -> pathlib.Path:
        return self.config_dir(system, fn_name, label) / "bin" / f"bench_{fn_name}"

    # run side
    def run_config_dir(self, system: str, fn_name: str, label: str) -> pathlib.Path:
        return self.run_root / system / fn_name / label

    def run_output_dir(self, system: str, fn_name: str, label: str) -> pathlib.Path:
        return self.run_config_dir(system, fn_name, label) / "output"

    def bench_marker(self, system: str, fn_name: str, label: str) -> pathlib.Path:
        """Per-config bench-attempted marker (touched whether the run
        succeeded or not -- see bench_one_config), sibling of that config's
        output/ dir. Lets doit save bench progress config-by-config instead
        of only per-group, so an interrupted bench resumes where it left
        off."""
        return self.run_config_dir(system, fn_name, label) / "bench.done"

    # Config-taking conveniences.
    def _id(self, c: compile_run.Config) -> tuple[str, str, str]:
        return (c.system, c.fn_name, c.label)

    def compile_marker_of(self, c: compile_run.Config) -> pathlib.Path:
        return self.compile_marker(*self._id(c))

    def bench_bin_of(self, c: compile_run.Config) -> pathlib.Path:
        return self.bench_bin(*self._id(c))

    def run_output_dir_of(self, c: compile_run.Config) -> pathlib.Path:
        return self.run_output_dir(*self._id(c))

    def bench_marker_of(self, c: compile_run.Config) -> pathlib.Path:
        return self.bench_marker(*self._id(c))

    def __div__(self, suffix):
        return MeasureRoots(self.compile_root / suffix, self.run_root / suffix)


# ── compile actions (fallible per config, never raise) ──────────────────────


def _digest(paths) -> str:
    """A checksum over the contents of `paths` (missing ones skipped), in
    order: what a marker records, so that doit's checksum of the marker moves
    exactly when what it stands for does."""
    h = hashlib.sha256()
    for path in paths:
        path = pathlib.Path(path)
        if path.is_file():
            h.update(path.name.encode())
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()


def compile_one(
    config: compile_run.Config,
    roots: MeasureRoots,
    marker: pathlib.Path | None = None,
) -> bool:
    """Never raises: a config that fails to compile is recorded (printed +
    left out of the marker's sibling bin/) but must not block sibling
    configs' bench task from running -- doit treats a raised exception as a
    hard failure and skips every downstream task that depends on it, which
    is more than we want for one bad config out of many. discover_compiled()
    already treats a missing bench_* binary as a per-config failure, so
    downstream stages tolerate this fine."""
    marker = marker or roots.compile_marker_of(config)
    compiled = compile_run.compile_config(config, compile_root=roots.compile_root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    error_file = config.dir(roots.compile_root) / "compile_error.txt"
    if not compiled.ok:
        print(
            f"  FAIL compile: {config.system} {config.fn_name} {config.label}: {compiled.error}"
        )
        # A binary left by an earlier, successful compile of this config
        # would pass for this one's: the bench would time stale code, and the
        # retry task would see nothing to retry.
        roots.bench_bin_of(config).unlink(missing_ok=True)
        error_file.write_text(f"{compiled.error}\n")
        # The error, so that a retry that fails differently, or succeeds,
        # reads as a change to the bench depending on this marker.
        marker.write_text(f"failed {_digest([error_file])}\n")
    else:
        error_file.unlink(missing_ok=True)
        # The binary itself: a recompile that changes the code invalidates
        # the bench, one that reproduces it does not.
        marker.write_text(f"ok {_digest([roots.bench_bin_of(config)])}\n")
    return True


def compile_best(
    config: compile_run.Config,
    pool_csv: pathlib.Path,
    roots: MeasureRoots,
    marker: pathlib.Path | None = None,
) -> bool:
    """compile_one, with config.params filled from the best row of a search's
    pool.csv first. Returns False (no marker) when the pool has no valid row
    -- the search found nothing, which IS a hard failure worth surfacing."""
    config.params = pools.best_in_pool(pool_csv)
    if not config.params:
        return False
    return compile_one(config, roots, marker)


# ── bench action (sequential hardware runs) ─────────────────────────────────
#
# A bench task must never share the machine: it times real hardware, so
# anything running beside it (another bench, or a compile) skews the
# wall-clock measurement. Give every task calling bench_one_config
# `"exclusive": True` -- doit's parallel runners then hold it until whatever
# is running has finished, and start nothing else while it runs. It is a
# scheduling property only, so it orders nothing and changes nothing about
# what is up to date; benches may run in any order.


def bench_one_config(
    config: compile_run.Config,
    roots: MeasureRoots,
    *,
    iters: int,
    processes: int = 1,
    warmups: int = 1,
    bench_marker: pathlib.Path | None = None,
    env: dict[str, str] | None = None,
    lock: pathlib.Path | None = None,
) -> bool:
    """Never raises but for `lock`, like compile_one: a config whose compile failed
    (compile.done marker present, no bench_* binary) is skipped rather than
    treated as a hard doit failure, so it doesn't block sibling configs'
    bench tasks. The bench.done marker is always touched, even when the
    hardware run itself fails, so a flaky config doesn't get retried on
    every doit invocation -- rerun it explicitly via the retry task
    (clear_failed_bench).

    `env` is set for the duration of the run and restored after: the RQ4
    stack benches under UPMEM_RT_CACHE=1 (the runtime residency cache), and
    nothing else must inherit that.

    `lock`, a file held for the run: if another process holds it -- another
    doit benching on the same hardware, which doit's `exclusive` does not
    see -- this raises at once, before anything is run or marked, rather
    than waiting for it."""
    with _held(lock, config):
        return _bench_env(
            config,
            roots,
            iters=iters,
            processes=processes,
            warmups=warmups,
            bench_marker=bench_marker,
            env=env,
        )


class InterleavedConfig:
    """A compiled config benched one process per round by bench_interleaved,
    beside other arms: its processes are spread over the rounds rather than
    run back to back, so a drift in the machine during the run reaches every
    arm of a round alike instead of whichever was benched at the time.

    What bench_one_config does in one go, in the three steps the rounds
    need, and with the same outcome: the processes' CSVs merged in the
    config's output directory, a failure in run_error.txt beside it, and the
    bench marker written either way."""

    def __init__(
        self,
        config: compile_run.Config,
        roots: MeasureRoots,
        *,
        iters: int,
        warmups: int,
        rounds: int,
        env: dict[str, str] | None = None,
        bench_marker: pathlib.Path | None = None,
    ):
        self.config, self.roots = config, roots
        self.iters, self.warmups, self.rounds, self.env = iters, warmups, rounds, env
        self.bench_marker = bench_marker or roots.bench_marker_of(config)
        self.compiled = compile_run.discover_compiled(
            [config], compile_root=roots.compile_root
        )[0]
        self.error: str | None = None

    def __str__(self) -> str:
        c = self.config
        return f"{c.system} {c.fn_name} {c.label}"

    def start(self) -> None:
        if not self.compiled.ok:
            print(f"  SKIP bench (not compiled): {self}")
            return
        self.output_dir = compile_run.start_run(
            self.compiled, run_root=self.roots.run_root
        )
        self.parts = compile_run.process_parts(self.output_dir, self.rounds)

    def run(self, k: int) -> None:
        """Process k; nothing once a process has failed."""
        if not self.compiled.ok or self.error:
            return
        part = self.parts[k]
        err = compile_run.run_process(
            self.compiled, part=part, iters=self.iters, env=self.env
        )
        if err and compile_run.is_dpu_allocation_error(err):
            # retry once: allocation races with whatever else holds ranks
            shutil.rmtree(part, ignore_errors=True)
            err = compile_run.run_process(
                self.compiled, part=part, iters=self.iters, env=self.env
            )
        self.error = err

    def finish(self) -> None:
        if self.compiled.ok:
            r = compile_run.finish_run(
                self.compiled,
                output_dir=self.output_dir,
                parts=self.parts,
                iters=self.iters,
                warmups=self.warmups,
                error=self.error,
            )
            if not r.ok:
                print(f"  FAIL run: {self}: {r.error[:200]}")
        self.bench_marker.parent.mkdir(parents=True, exist_ok=True)
        output = self.roots.run_output_dir_of(self.config)
        timings = sorted(output.rglob("*.csv")) if output.exists() else []
        self.bench_marker.write_text(f"{_digest(timings)}\n")


def bench_interleaved(arms, *, rounds: int, lock: pathlib.Path | None, holder) -> bool:
    """`rounds` rounds, each running one process of every arm, the arms'
    order rotated by one each round so that none is always first or always
    after the same neighbour. An arm is anything with start(), run(k) and
    finish() -- InterleavedConfig, or a baseline's harness. `holder` (with
    system, fn_name and label) names the run in the bench lock."""
    with _held(lock, holder):
        for arm in arms:
            arm.start()
        for k in range(rounds):
            shift = k % len(arms) if arms else 0
            for arm in arms[shift:] + arms[:shift]:
                arm.run(k)
        for arm in arms:
            arm.finish()
    return True


class BenchLockHeld(RuntimeError):
    """Another process is benching on the same hardware."""


class GovernorNotPerformance(RuntimeError):
    """The CPU frequency governor is not `performance`."""


class NotInBenchSession(RuntimeError):
    """A bench run niced, or outside a bench session."""


_GOVERNORS = pathlib.Path("/sys/devices/system/cpu")


def check_bench_session() -> None:
    """NotInBenchSession unless this process runs at nice 0 inside a bench
    session (BENCH_SESSION=1, set by the artifact's
    evaluation/tools/bench_session.sh).

    A nice is inherited by everything a shell starts, and an unprivileged
    user cannot lower it again: a session started at nice 5 benched all it
    ran at 5, behind every other process on the machine. The session runs
    the bench at nice 0 on all CPUs but one core, and confines the user's
    other processes (editor, other sessions' compiles) to that core while it
    runs."""
    nice = os.getpriority(os.PRIO_PROCESS, 0)
    if nice > 0:
        raise NotInBenchSession(f"running at nice {nice}: not benching")
    if os.environ.get("BENCH_SESSION") != "1":
        raise NotInBenchSession(
            "not in a bench session (evaluation/tools/bench_session.sh): not benching"
        )


def check_governor() -> None:
    """GovernorNotPerformance unless every core's governor is `performance`.

    Under `powersave` (what a reboot leaves, and what nothing on the bench
    machine sets back) host-side work -- program loads, gathers, DPU
    allocations -- runs 1.5-2x slower while kernels are untouched, so a
    measurement taken then compares with nothing taken otherwise. Setting
    it needs root: echo performance into every scaling_governor."""
    others = {}
    for path in _GOVERNORS.glob("cpu[0-9]*/cpufreq/scaling_governor"):
        governor = path.read_text().strip()
        if governor != "performance":
            others.setdefault(governor, []).append(path.parent.parent.name)
    if others:
        where = "; ".join(f"{g} on {len(c)} cpus" for g, c in sorted(others.items()))
        raise GovernorNotPerformance(
            f"CPU frequency governor is not `performance` ({where}): not benching"
        )


@contextlib.contextmanager
def _held(lock: pathlib.Path | None, config: compile_run.Config):
    """An exclusive flock on `lock` for the duration, or BenchLockHeld; and
    GovernorNotPerformance or NotInBenchSession first, lock or not. The kernel drops the flock
    when its holder exits, so there is nothing stale to clean up after a
    crash."""
    check_governor()
    check_bench_session()
    if lock is None:
        yield
        return
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.seek(0)
            holder = fh.read().strip() or "unknown"
            raise BenchLockHeld(
                f"{lock} is held by {holder}: another process is benching on this"
                f" hardware; not benching {config.system} {config.fn_name}"
                f" {config.label}"
            ) from None
        fh.seek(0)
        fh.truncate()
        fh.write(
            f"pid {os.getpid()} ({config.system} {config.fn_name} {config.label})\n"
        )
        fh.flush()
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _bench_env(
    config: compile_run.Config,
    roots: MeasureRoots,
    *,
    iters: int,
    processes: int,
    warmups: int,
    bench_marker: pathlib.Path | None,
    env: dict[str, str] | None,
) -> bool:
    saved: dict[str, str | None] = {}
    for k, v in (env or {}).items():
        saved[k] = os.environ.get(k)
        os.environ[k] = v
    try:
        return _bench_one_config(
            config,
            roots,
            iters=iters,
            processes=processes,
            warmups=warmups,
            bench_marker=bench_marker,
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _bench_one_config(
    config: compile_run.Config,
    roots: MeasureRoots,
    *,
    iters: int,
    processes: int = 1,
    warmups: int = 1,
    bench_marker: pathlib.Path | None = None,
) -> bool:
    bench_marker = bench_marker or roots.bench_marker_of(config)
    compiled = compile_run.discover_compiled([config], compile_root=roots.compile_root)[
        0
    ]
    if not compiled.ok:
        print(
            f"  SKIP bench (not compiled): {config.system} {config.fn_name} {config.label}"
        )
    else:
        r = compile_run.run_config(
            compiled,
            run_root=roots.run_root,
            iters=iters,
            processes=processes,
            warmups=warmups,
        )
        if not r.ok and compile_run.is_dpu_allocation_error(r.error):
            # retry once: allocation races with whatever else holds ranks
            r = compile_run.run_config(
                compiled,
                run_root=roots.run_root,
                iters=iters,
                processes=processes,
                warmups=warmups,
            )
        if not r.ok:
            print(
                f"  FAIL run: {config.system} {config.fn_name} {config.label}: {r.error[:200]}"
            )
    bench_marker.parent.mkdir(parents=True, exist_ok=True)
    # What the run left, so that whatever reads it downstream sees a re-bench.
    output = roots.run_output_dir_of(config)
    timings = sorted(output.rglob("*.csv")) if output.exists() else []
    bench_marker.write_text(f"{_digest(timings)}\n")
    return True


# ── retry actions ────────────────────────────────────────────────────────────


def clear_failed_compiles(configs, roots: MeasureRoots) -> int:
    """Delete the compile output of every config whose compile.done marker
    exists but whose bench_* binary doesn't -- i.e. every config compile_one
    recorded as failed instead of leaving broken. With the marker gone, the
    next doit run sees a missing target and retries just those configs;
    configs that already compiled are untouched. Returns how many were
    cleared."""
    n = 0
    for c in configs:
        marker = roots.compile_marker_of(c)
        bench_bin = roots.bench_bin_of(c)
        if not marker.exists():
            continue  # never compiled: nothing to retry, the next run does it
        if (
            c.dir(roots.compile_root) / "compile_error.txt"
        ).exists() or not bench_bin.exists():
            print(f"  retry: {c.system} {c.fn_name} {c.label}")
            shutil.rmtree(marker.parent)
            n += 1
    print(f"cleared {n} failed compile(s)")
    return n


def clear_failed_bench(configs, roots: MeasureRoots) -> int:
    """Delete the bench.done marker of every config whose compile succeeded
    but whose run didn't leave a measurable result (measurements.net_time_ms
    is None) -- i.e. every config that failed on hardware instead of just
    being un-benched yet. With the marker gone, the next doit bench run
    retries just those configs. Returns how many were cleared."""
    n = 0
    for c in configs:
        bin_path = roots.bench_bin_of(c)
        bench_marker = roots.bench_marker_of(c)
        if not (bin_path.exists() and bench_marker.exists()):
            continue
        output_dir = roots.run_output_dir_of(c)
        if measurements.net_time_ms(output_dir) is None:
            print(f"  retry bench: {c.system} {c.fn_name} {c.label}")
            bench_marker.unlink()
            n += 1
    print(f"cleared {n} failed bench(es)")
    return n
