"""Compile one fixed configuration down to a real UPMEM binary (via
Config.lower -- either cinmopt.eval_solution_lowerer for CINM 2.0 or
cinm1.lowerer for CINM 1.0 -- + this package's own bench-single Makefile
target) and benchmark it on hardware. compute_cost/compute_costs offer a
much cheaper alternative (the Makefile's costs-only target) for when only
the cost model's predicted breakdown is needed, not an actual binary."""

from __future__ import annotations

import traceback
import csv
import dataclasses
import os
import pathlib
import shlex
import shutil
import subprocess
from typing import Callable

from tqdm import tqdm

from . import parallel, paths
from .paths import COMPILE_MAKEFILE_DIR


@dataclasses.dataclass
class Config:
    system: str  # caller-defined tag, e.g. "cinm1" / "cinm2" -- keeps compile/run dirs apart
    fn_name: str
    label: str  # unique id within fn_name, e.g. a BO seed or "D8_T4"
    params: (
        dict  # dpus/tasklets (+ whatever else); informational, e.g. DPU-cap accounting
    )
    fn_module: pathlib.Path  # single-function source .mlir
    prim: str  # e.g. "gemv" / "red", passed as bench-single's PRIM=
    lower: Callable[
        [pathlib.Path, pathlib.Path, pathlib.Path], subprocess.CompletedProcess
    ]
    # lower(fn_module, out_file, log_file) -> CompletedProcess; produces
    # out_file at the "upmem dialect" stage bench-single expects as input.
    # Further make variables for bench-single, e.g. BENCH_DRIVER for a
    # function whose driver is not the suite's <prim>.cpp.
    make_vars: dict[str, str] = dataclasses.field(default_factory=dict)
    # host_kernels(ir_dir) -> make variables: another compiler's kernels for
    # the host blocks. The outlined host module (HOST_OUTLINE=1, its
    # manifest and object in ir_dir) is built first; the variables returned
    # (HOST_KERNEL_OBJS, HOST_KERNEL_LDFLAGS) link the replacements.
    host_kernels: Callable[[pathlib.Path], dict[str, str]] | None = None

    def dir(self, root: pathlib.Path):
        return root / self.system / self.fn_name / self.label


@dataclasses.dataclass
class CompiledConfig:
    config: Config
    compile_dir: pathlib.Path
    ok: bool
    error: str = ""

    @property
    def num_dpus(self) -> int:
        return int(self.config.params.get("dpus", 1))


@dataclasses.dataclass
class RunResult:
    compiled: CompiledConfig
    ok: bool
    output_dir: pathlib.Path
    error: str = ""


def _write_config_csv(config: Config, config_dir: pathlib.Path) -> None:
    with open(config_dir / "config.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["system", "fn_name", "label", *config.params.keys()]
        )
        writer.writeheader()
        writer.writerow(
            {
                "system": config.system,
                "fn_name": config.fn_name,
                "label": config.label,
                **config.params,
            }
        )


def _lower_config(
    config: Config, config_dir: pathlib.Path
) -> tuple[pathlib.Path, subprocess.CompletedProcess]:
    """Shared prefix of compile_config/compute_cost: write config.csv, then
    lower config.fn_module to config_dir/lowered.mlir (the "upmem dialect"
    stage the Makefile takes over from)."""
    config_dir.mkdir(parents=True, exist_ok=True)
    _write_config_csv(config, config_dir)
    lowered = config_dir / "lowered.mlir"
    r = config.lower(
        config.fn_module, lowered, config_dir / "cinm-opt.log", **config.params
    )
    return lowered, r


def _run_make(
    fn_name: str,
    prim: str,
    config_dir: pathlib.Path,
    ir_dir: pathlib.Path,
    lowered: pathlib.Path,
    *,
    target: str,
    extra_vars: dict[str, str] | None = None,
    force: bool = False,
    write_script: bool = True,
) -> subprocess.CompletedProcess:
    """`force` passes -B, for the callers whose inputs did not change but
    whose *compiler* did; `write_script` off keeps make.sh describing how the
    config was built rather than the last thing that touched its ir/."""
    # The makefile is told where the tools and the suites are rather than
    # deriving them from a checkout root, so that what it compiles against is
    # the build the pipeline is already driving.
    cmd = [
        "make",
        "-C",
        str(COMPILE_MAKEFILE_DIR),
        *(["-B"] if force else []),
        f"CINM_BIN={paths.bin_dir()}",
        f"BENCH_DIR={paths.benchmarks_dir()}",
        f"SRC_MLIR={lowered.resolve()}",
        f"IR_DIR={ir_dir.resolve()}",
        f"BENCH_FN={fn_name}",
        f"PRIM={prim}",
        *(f"{k}={v}" for k, v in (extra_vars or {}).items()),
        target,
    ]
    if write_script:
        with open(config_dir / "make.sh", "w") as f:
            f.write(f"#!/bin/sh\n{shlex.join(cmd)}\n")
    return subprocess.run(cmd, capture_output=True, text=True)


def compile_config(config: Config, *, compile_root: pathlib.Path) -> CompiledConfig:
    config_dir = (
        pathlib.Path(compile_root) / config.system / config.fn_name / config.label
    )
    lowered, r = _lower_config(config, config_dir)
    if r.returncode != 0:
        return CompiledConfig(
            config, config_dir, False, f"cinm-opt failed, see {config_dir}/cinm-opt.log"
        )

    ir_dir, bin_dir = config_dir / "ir", config_dir / "bin"
    make_vars = dict(config.make_vars)
    if config.host_kernels:
        make_vars["HOST_OUTLINE"] = "1"
        host_o = (ir_dir / f"{config.fn_name}.host.o").resolve()
        r = _run_make(
            config.fn_name,
            config.prim,
            config_dir,
            ir_dir,
            lowered,
            target=str(host_o),
            extra_vars=make_vars,
            write_script=False,
        )
        if r.returncode != 0:
            (config_dir / "make_stderr.txt").write_text(r.stderr)
            return CompiledConfig(
                config, config_dir, False, f"make failed:\n{r.stderr[-10000:]}"
            )
        try:
            make_vars |= config.host_kernels(ir_dir)
        except Exception as err:  # noqa: BLE001 -- reported as the config's failure
            (config_dir / "host_kernels_error.txt").write_text(str(err))
            return CompiledConfig(config, config_dir, False, f"host kernels: {err}")
    r = _run_make(
        config.fn_name,
        config.prim,
        config_dir,
        ir_dir,
        lowered,
        target="bench-single",
        extra_vars={**make_vars, "BIN_DIR": str(bin_dir.resolve())},
    )
    if r.returncode != 0:
        (config_dir / "make_stderr.txt").write_text(r.stderr)
        return CompiledConfig(
            config, config_dir, False, f"make failed:\n{r.stderr[-10000:]}"
        )

    return CompiledConfig(config, config_dir, True)


def compute_cost(config: Config, *, compile_root: pathlib.Path) -> CompiledConfig:
    """Like compile_config, but only predicts costs (cinm-opt's
    --upmem-annotate-costs, via the Makefile's costs-only target) instead of
    compiling all the way to a linked hardware binary -- skips DPU kernel
    compilation and host object/link entirely. Produces the same
    config_dir/{config.csv,ir/cost.csv} layout compile_config does (no
    config_dir/bin), so aggregate.aggregate_predicted_costs works unchanged
    on either, or a mix of both under the same compile_root."""
    config_dir = (
        pathlib.Path(compile_root) / config.system / config.fn_name / config.label
    )
    lowered, r = _lower_config(config, config_dir)
    if r.returncode != 0:
        (config_dir / "compile_error.txt").write_text("cinm-opt error, see log")
        return CompiledConfig(
            config, config_dir, False, f"cinm-opt failed, see {config_dir}/cinm-opt.log"
        )

    ir_dir = config_dir / "ir"
    r = _run_make(
        config.fn_name,
        config.prim,
        config_dir,
        ir_dir,
        lowered,
        target="costs-only",
        extra_vars=config.make_vars,
    )
    if r.returncode != 0:
        (config_dir / "compile_error.txt").write_text(r.stderr)
        return CompiledConfig(
            config, config_dir, False, f"make failed:\n{r.stderr[-10000:]}"
        )

    return CompiledConfig(config, config_dir, True)


def recompute_cost(config_dir: pathlib.Path, *, prim: str) -> str | None:
    """Re-price an already-compiled config: re-run the cost-annotation pass
    over its existing lowered.mlir and rewrite ir/cost.csv. Returns an error
    message, or None on success.

    Unlike compute_cost this does not lower anything. Lowering is what turns
    a config's parameters into a program, and that does not change when the
    cost model does -- so when the model is refit or fixed, the whole sample
    can be re-priced without recompiling it, and the predictions stay
    comparable to measurements taken from the binaries already on disk.

    The pass is forced (-B): its input is unchanged and only cinm-opt itself
    is newer, which make cannot see. CINM_OPT is passed rather than left to
    the Makefile's own default so that the binary priced against is the one
    the caller can name as a dependency, paths.cinm_opt(). It runs through
    the client beside it: pricing one config takes milliseconds, starting
    cinm-opt half a second."""
    lowered = config_dir / "lowered.mlir"
    if not lowered.exists():
        return f"no lowered.mlir in {config_dir}"
    r = _run_make(
        config_dir.parent.name,
        prim,
        config_dir,
        config_dir / "ir",
        lowered,
        target="costs-only",
        extra_vars={"CINM_OPT": str(paths.cinm_opt_client())},
        force=True,
        write_script=False,
    )
    if r.returncode != 0:
        return f"make costs-only failed:\n{r.stderr[-4000:]}"
    return None


def _merge_process_outputs(
    output_dir: pathlib.Path, parts: list[pathlib.Path], iters: int, warmups: int = 1
) -> None:
    """Fold the CSVs of several processes' runs into one set in `output_dir`.

    Every row gains `process` (0, 1, ...) and `warmup` (1 for the process's
    first `warmups` iterations), and process p's iterations are renumbered
    from p * iters, so an iteration number still names one inference: the
    readers group by it, and two processes' iteration 3 must not be summed
    as one."""
    names = sorted({f.name for part in parts for f in part.glob("*.csv")})
    for name in names:
        header: list[str] | None = None
        rows: list[list[str]] = []
        for process, part in enumerate(parts):
            path = part / name
            if not path.exists():
                continue
            with path.open(newline="") as fh:
                reader = csv.reader(fh)
                part_header = next(reader, None)
                if part_header is None:
                    continue
                header = header or part_header
                it = part_header.index("iter" if "iter" in part_header else "iteration")
                for row in reader:
                    if not row:
                        continue
                    first = int(row[it]) < warmups
                    row[it] = str(int(row[it]) + process * iters)
                    rows.append(row + [str(process), "1" if first else "0"])
        if header is None:
            continue
        with (output_dir / name).open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(header + ["process", "warmup"])
            writer.writerows(rows)


def run_config(
    compiled: CompiledConfig,
    *,
    run_root: pathlib.Path,
    iters: int,
    processes: int = 1,
    warmups: int = 1,
) -> RunResult:
    """Run a compiled config's benchmark `processes` times, `iters` iterations
    each, the first `warmups` of each being warmups. Transfer times move between
    processes as well as between iterations -- a 512 MB scatter measured
    27 to 35 ms by process -- so a median over one process's iterations can
    rank near-ties by which process got lucky. With several, the CSVs are
    merged, see _merge_process_outputs.

    The three steps are public for a caller that interleaves the processes
    of several configs (start_run, run_process for each, finish_run)."""
    if not compiled.ok:
        return RunResult(compiled, False, pathlib.Path(), "not compiled")
    output_dir = start_run(compiled, run_root=run_root)
    parts = process_parts(output_dir, processes)
    err = None
    for part in parts:
        err = run_process(compiled, part=part, iters=iters)
        if err:
            break
    return finish_run(
        compiled,
        output_dir=output_dir,
        parts=parts,
        iters=iters,
        warmups=warmups,
        error=err,
    )


def run_output_dir(compiled: CompiledConfig, run_root: pathlib.Path) -> pathlib.Path:
    cfg = compiled.config
    return pathlib.Path(run_root) / cfg.system / cfg.fn_name / cfg.label / "output"


def process_parts(output_dir: pathlib.Path, processes: int) -> list[pathlib.Path]:
    """Where each process writes: the output directory itself for one, a
    directory per process for several, merged by finish_run."""
    return (
        [output_dir]
        if processes == 1
        else [output_dir / f"process{p}" for p in range(processes)]
    )


def start_run(compiled: CompiledConfig, *, run_root: pathlib.Path) -> pathlib.Path:
    """The config's output directory, emptied.

    Everything this config left behind last time goes, before the hardware
    gets a chance to leave nothing: a run that fails writes no CSVs, so
    anything surviving here would be read as this run's measurement. That is
    worse than a hole -- measurements.net_time_ms() finds a number,
    clear_failed_bench() therefore never retries the config, and the stale
    timing (from a different build) reaches the aggregate unnoticed."""
    output_dir = run_output_dir(compiled, run_root)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir.parent / "run_error.txt").unlink(missing_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_process(
    compiled: CompiledConfig,
    *,
    part: pathlib.Path,
    iters: int,
    env: dict[str, str] | None = None,
) -> str | None:
    """One process of the benchmark, `iters` iterations, its CSVs into
    `part`; its stderr if it failed, else None. `env` is added to this
    process's environment only."""
    cfg = compiled.config
    bin_dir = compiled.compile_dir / "bin"
    part.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(
            [str(bin_dir / f"bench_{cfg.fn_name}"), str(part), str(iters)],
            capture_output=True,
            text=True,
            cwd=str(bin_dir / cfg.fn_name),
            env={**os.environ, **env} if env else None,
        )
        if r.returncode != 0:
            return r.stderr or f"exit status {r.returncode}"
    except Exception:
        traceback.print_exc()
        return traceback.format_exc()
    return None


def finish_run(
    compiled: CompiledConfig,
    *,
    output_dir: pathlib.Path,
    parts: list[pathlib.Path],
    iters: int,
    warmups: int,
    error: str | None,
) -> RunResult:
    """The processes' CSVs merged into `output_dir` (when there were several
    and none failed), or the failure recorded beside it."""
    if len(parts) > 1:
        if not error:
            _merge_process_outputs(output_dir, parts, iters, warmups)
        for part in parts:
            shutil.rmtree(part, ignore_errors=True)
    if error:
        (output_dir.parent / "run_error.txt").write_text(error)
        return RunResult(compiled, False, output_dir, error[-1000:])
    return RunResult(compiled, True, output_dir)


def discover_compiled(
    configs: list[Config], *, compile_root: pathlib.Path
) -> list[CompiledConfig]:
    """Reconstruct CompiledConfig entries for configs already compiled by a
    previous compile_configs() run, without recompiling -- for --run-only."""
    results = []
    for config in configs:
        config_dir = (
            pathlib.Path(compile_root) / config.system / config.fn_name / config.label
        )
        bench_bin = config_dir / "bin" / f"bench_{config.fn_name}"
        if bench_bin.exists():
            results.append(CompiledConfig(config, config_dir, True))
        else:
            results.append(
                CompiledConfig(
                    config,
                    config_dir,
                    False,
                    f"not compiled yet (expected {bench_bin})",
                )
            )
    return results


def is_dpu_allocation_error(error: str) -> bool:
    """A transient failure to get DPUs -- the SDK's allocation error, or a
    rank refusing its internal state reset at allocation -- as opposed to a
    failure of the program run on them. Worth one immediate retry, in a
    fresh process."""
    text = error.lower()
    return (
        "allocation error" in text
        or "internal state reset failed" in text
        or "dpu error (internal error)" in text
    )


def compile_configs(
    configs: list[Config],
    *,
    compile_root: pathlib.Path,
    workers: int = 8,
    label: str = None,
) -> list[CompiledConfig]:
    """Compile every config in parallel (threads -- the actual work happens
    in spawned cinm-opt/make subprocesses either way, and a lambda closure
    can't be pickled for ProcessPoolExecutor). Returns one CompiledConfig per
    input config, in no particular order."""
    compiled = parallel.run_parallel(
        configs,
        lambda c: compile_config(c, compile_root=compile_root),
        workers=workers,
        desc="compile" if not label else f"compile {label:<10}",
        use_threads=True,
    )
    for c in compiled:
        if not c.ok:
            print(
                f"  FAIL compile: {c.config.system} {c.config.fn_name} {c.config.label}: {c.error}"
            )
    return compiled


def compute_costs(
    configs: list[Config],
    *,
    compile_root: pathlib.Path,
    workers: int = 8,
    label: str = None,
) -> list[CompiledConfig]:
    """Predict costs for every config in parallel -- see compute_cost. Much
    cheaper than compile_configs: skips DPU kernel compilation and host
    object/link entirely, just the cinm-opt cost-annotation pass."""
    predicted = parallel.run_parallel(
        configs,
        lambda c: compute_cost(c, compile_root=compile_root),
        workers=workers,
        desc="cost" if not label else f"cost {label:<10}",
        use_threads=True,
    )
    for c in predicted:
        if not c.ok:
            print(
                f"  FAIL cost: {c.config.system} {c.config.fn_name} {c.config.label}: {c.error}"
            )
    return predicted


def run_configs(
    compiled: list[CompiledConfig], *, run_root: pathlib.Path, iters: int = 10
) -> list[RunResult]:
    """Benchmark every compiled config one at a time -- sequential, not
    parallel, for accurate wall-clock timing (concurrent hardware runs
    contend for host/DPU resources and skew measurements). Configs that
    failed to compile are passed through as failed RunResults. Retries once,
    immediately, on a transient DPU allocation error."""
    results = []
    for c in tqdm(compiled, desc="run"):
        if not c.ok:
            results.append(RunResult(c, False, pathlib.Path(), c.error))
            continue
        r = run_config(c, run_root=run_root, iters=iters)
        if not r.ok and is_dpu_allocation_error(r.error):
            r = run_config(c, run_root=run_root, iters=iters)
        if not r.ok:
            print(
                f"  FAIL run: {c.config.system} {c.config.fn_name} {c.config.label}: {r.error[:200]}"
            )
        results.append(r)
    return results
