"""Measure and profile the muse-glimmer-30b-sft-lora-1gpu reference row on one Modal H200, from this checkout.

modal run competition/modal_profile.py --points 4096x1,16384x1

HALO_CHECKOUT names another tree to upload, such as a clean clone, as the live .git changes under other tools.
"""

import os
from pathlib import Path

import modal

ROW = "muse-glimmer-30b-sft-lora-1gpu"
BASE = "70cd62be9e925056afac9b8fa005bb72573079f8"  # base_commit in competition/submission.yaml
CHECKOUT = Path(os.environ.get("HALO_CHECKOUT") or Path(__file__).resolve().parents[1])
SRC = "/src"
VOL = "/mnt/halo"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": SRC,
            "HF_HOME": f"{VOL}/hf",
            "HF_DATASETS_CACHE": f"{VOL}/hf/datasets",
            "TMPDIR": f"{VOL}/tmp",
            "HALO_DATA_ROOT": VOL,
            "REF_ROOT": f"{VOL}/reference",
            "HALO_IN_CONTAINER": "1",
        }
    )
    # The image's own Halo (1.3.0) has no Muse; run this checkout instead.
    .add_local_dir(CHECKOUT, SRC, ignore=["**/__pycache__", "**/.ruff_cache", "**/.pytest_cache"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-muse-glimmer-profile")


def _sh(cmd: list[str], log: Path, env: dict | None = None) -> int:
    import os
    import subprocess

    log.parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    with log.open("w") as fh:
        rc = subprocess.run(cmd, cwd=SRC, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}).returncode
    print(f"rc={rc}; tail of {log}:\n" + "\n".join(log.read_text().splitlines()[-25:]), flush=True)
    return rc


@app.function(image=image, gpu="H200", volumes={VOL: volume}, timeout=3 * 3600)
def profile(points: str, tag: str, env: str = "") -> str:
    import subprocess

    os.environ.update(kv.split("=", 1) for kv in env.split(",") if kv)

    for d in ("hf/datasets", "tmp", "reference"):
        Path(VOL, d).mkdir(parents=True, exist_ok=True)
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    out = Path(VOL, "profile", tag)
    compare = ["python", "scripts/benchmarks/reference/compare.py"]
    seqs = sorted({p.split("x")[0] for p in points.split(",")})
    # Download the weights first so the measured launch's timeout never covers a 60 GB fetch.
    _sh(["python", "-c", "from huggingface_hub import snapshot_download as d; "
         "d('meta-models/Muse-Glimmer-30B', revision='1297fd7dfeac4598948a5d15886968435c81c2b7')"], out / "download.log")
    _sh([*compare, "data", ROW, *[a for s in seqs for a in ("--seq", s)]], out / "data.log")
    volume.commit()

    report = []
    for point in points.split(","):
        mdir = out / f"measure-{point}"
        rc = _sh([*compare, "measure", ROW, "--point", point, "--out", str(mdir)], out / f"measure-{point}.log")
        report.append(f"## measure {point}: rc={rc}\n" + (out / f"measure-{point}.log").read_text()[-3000:])
        config = next(mdir.rglob("config.yaml"), None)
        if config is None:
            report.append(f"no rendered config under {mdir}")
            continue
        pdir = out / f"trace-{point}"
        rc = _sh(
            ["python", "scripts/training/sft.py", str(config), "--max_steps=10", f"--output_dir={out}/ckpt-{point}",
             "--enable_torch_profiler=true", f"--profiler_output_dir={pdir}"],
            out / f"profile-{point}.log",
            {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        )
        tops = sorted(pdir.glob("*top_ops.txt"))
        report.append(f"## profile {point}: rc={rc}\n" + "\n".join(t.read_text() for t in tops))
        volume.commit()

    text = "\n\n".join(report)
    (out / "report.txt").write_text(text)
    volume.commit()
    os.sync()
    return text


@app.function(image=image, gpu="H200", volumes={VOL: volume}, timeout=8 * 3600)
def compare_run(points: str, repeats: int, tag: str) -> str:
    """`compare.py run` of the base commit and this checkout, interleaved, on one H200."""
    for d in ("hf/datasets", "tmp", "reference"):
        Path(VOL, d).mkdir(parents=True, exist_ok=True)
    out = Path(VOL, "compare", tag)
    compare = ["python", "scripts/benchmarks/reference/compare.py"]
    _sh(["python", "-c", "from huggingface_hub import snapshot_download as d; "
         "d('meta-models/Muse-Glimmer-30B', revision='1297fd7dfeac4598948a5d15886968435c81c2b7')"], out / "download.log")
    volume.commit()
    only = ["--points", points] if points else []  # empty: the row's whole sweep
    rc = _sh([*compare, "run", ROW, "--base", BASE, "--repeats", str(repeats), *only, "--out", str(out / "results")],
             out / "run.log")
    _sh([*compare, "report", str(out / "results")], out / "report.log")
    volume.commit()
    return f"rc={rc}\n" + (out / "report.log").read_text()[-6000:]


@app.local_entrypoint()
def compare(points: str = "", repeats: int = 3, tag: str = "compare"):
    print(compare_run.remote(points, repeats, tag))


@app.function(image=image, gpu="H200", timeout=1800)
def gpu_test(path: str) -> str:
    import subprocess

    r = subprocess.run(["python", path], cwd=SRC, capture_output=True, text=True)
    return f"rc={r.returncode}\n{r.stdout[-6000:]}\n{r.stderr[-6000:]}"


@app.local_entrypoint()
def test(path: str = "tests/gpu/models/test_muse_glimmer_norms.py"):
    print(gpu_test.remote(path))


@app.local_entrypoint()
def main(points: str = "4096x1,16384x1", tag: str = "base", env: str = ""):
    text = profile.remote(points, tag, env)
    print(text)
