#!/usr/bin/env python
# run every stage
# usage: python scripts/run.py [--smoke|--refine]
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import psutil
from weights import MODELS, REV, ROOT

################## folders and threads ##################
os.chdir(ROOT)
for folder in (
    "logs/smoke/results",
    "logs/smoke/data",
    "logs/smoke/derived",
    "results",
    "data",
    "figures",
    ".mpl",
    ".tmp",
):
    Path(folder).mkdir(exist_ok=True, parents=True)
os.environ.update(
    TEMP=str(ROOT / ".tmp"),
    TMP=str(ROOT / ".tmp"),
    TMPDIR=str(ROOT / ".tmp"),
    MPLCONFIGDIR=str(ROOT / ".mpl"),
    MPLBACKEND="Agg",
    HF_HUB_OFFLINE="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="6",
    OMP_NUM_THREADS="6",
    PYTHONUTF8="1",
)
start = time.monotonic()


# size of our outputs
def disk():
    return sum(
        f.stat().st_size
        for d in ["logs", "data", "results", "figures"]
        for f in Path(d).rglob("*")
        if f.is_file()
    )


def log(name, header, row):
    path = Path("logs", name + ".tsv")
    with path.open("a", encoding="utf8") as out:
        if out.tell() == 0:
            print(header, file=out)
        print(*row, sep="\t", file=out)


def commit_free():
    # RAM plus paging file
    if sys.platform != "win32":
        return float("inf")
    import ctypes

    info = (ctypes.c_size_t * 16)()
    if not ctypes.windll.psapi.GetPerformanceInfo(info, ctypes.sizeof(info)):
        raise ctypes.WinError()
    return (info[2] - info[1]) * info[10]


def run(mode, step, args):
    print(mode, step, flush=True)
    before = disk()
    # enough memory to start
    if commit_free() < (
        2_000_000_000 if step in ("02_predict", "04_features") else 550_000_000
    ):
        raise SystemExit("not enough free memory, please close some programs before running " + step)
    then = time.monotonic()
    process = subprocess.Popen(
        [sys.executable, "-u", *args],
        cwd=ROOT / "logs/smoke" if mode == "smoke" else ROOT,
    )
    # watch memory, time, disk
    proc = psutil.Process(process.pid)
    peak = 0
    check = then
    reason = None
    processes = [proc]
    while process.poll() is None:
        try:
            processes = [proc, *proc.children(recursive=True)]
            info = [p.memory_info() for p in processes]
            peak = max(
                peak,
                sum(m.rss for m in info),
                max(getattr(m, "peak_wset", 0) for m in info),
            )
        except psutil.NoSuchProcess:
            continue
        except (MemoryError, OSError) as error:
            reason = f"we could not read the memory use, so we stopped: {error}"
            for p in reversed(processes):
                if p.is_running():
                    p.kill()
            break
        now = time.monotonic()
        if (
            peak >= 11_500_000_000
            or commit_free() < 250_000_000
            or now - start >= 7190
            or (now >= check and disk() > 5_850_000_000)
        ):
            reason = "the memory, time or disk limit was reached, so we stopped"
            for p in reversed(processes):
                if p.is_running():
                    p.kill()
            break
        if now >= check:
            check = now + 3
        time.sleep(0.1)
    code = process.wait()
    log(
        "refinement_runtime" if mode == "refine" else "runtime",
        "mode\tstep\tseconds\tpeak_rss_bytes\texit_code",
        [mode, step, round(time.monotonic() - then, 3), peak, code],
    )
    log(
        "refinement_disk" if mode == "refine" else "disk_usage",
        "mode\tstep\tbefore_bytes\tafter_bytes",
        [mode, step, before, disk()],
    )
    if reason or code:
        raise SystemExit(reason or code)


def stages(smoke):
    for n in range(1, 5 if smoke else 8):
        (script,) = Path("scripts").glob(f"{n:02}_*.py")
        run(
            "smoke" if smoke else "full",
            script.stem,
            [str(script.resolve())] + (["--smoke"] if smoke else []),
        )


if __name__ == "__main__":
    # sensitivity checks only
    if sys.argv[1:] == ["--refine"]:
        run("refine", "pytest", ["-m", "pytest", "-q"])
        for name in (
            "verify",
            "fold_sensitivity",
            "correspondence",
            "replay",
            "summarize_refinement",
        ):
            run("refine", name, [f"scripts/{name}.py"])
        raise SystemExit(0)
    if sys.argv[1:] not in ([], ["--smoke"]):
        raise SystemExit("usage: bash run_all.sh [--smoke|--refine]")
    # software and computer versions
    versions = {
        p: md.version(p)
        for p in [
            "torch",
            "torchvision",
            "viscy-models",
            "pytorch-metric-learning",
            "monai",
            "google-crc32c",
            "timm",
            "numpy",
            "scipy",
            "zarr",
            "numcodecs",
            "iohub",
            "pandas",
            "scikit-image",
            "scikit-learn",
            "matplotlib",
            "seaborn",
            "psutil",
            "requests",
            "pytest",
        ]
    }
    versions.update(
        python=sys.version,
        platform=platform.platform(),
        cpu=platform.processor(),
        logical_cpus=os.cpu_count(),
        ram=psutil.virtual_memory().total,
        model_revision=REV,
        checkpoints=MODELS,
    )
    versions.update(device="cpu", torch_threads_max=6)
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            versions["cpu_model"] = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    path = Path(
        "logs/smoke/versions.json" if "--smoke" in sys.argv else "logs/versions.json"
    )
    path.write_text(json.dumps(versions, indent=2))
    # one field, then tests
    stages(True)
    run("gate", "pytest", ["-m", "pytest", "-q"])
    # then everything
    if "--smoke" not in sys.argv:
        stages(False)
        Path("logs/full_run.json").write_text(
            json.dumps(
                dict(
                    elapsed_seconds=time.monotonic() - start,
                    output_bytes=disk(),
                    peak_step_rss_bytes=max(
                        int(row.split("\t")[3])
                        for row in Path("logs/runtime.tsv")
                        .read_text()
                        .splitlines()[-12:]
                    ),
                ),
                indent=2,
            )
        )
