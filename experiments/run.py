"""Execute a local experiment suite and retain its outputs outside version control."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "build/experiments"
SUITES = json.loads((HERE / "configs/suites.json").read_text())


def check_inputs(suite):
    if suite == "nfuq":
        for name in ("train", "val", "test"):
            path = ROOT / "build/nfuq" / name / "flows_tabular.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"{path} missing. See data/public_loaders/README.md")
    elif not (ROOT / "data/lab_metadata/zeek_lab_metadata_v1.parquet").is_file():
        raise FileNotFoundError("Missing Zeek lab metadata")


def run(suite):
    config = SUITES[suite]
    check_inputs(suite)
    env = os.environ.copy()
    # A shell configured for an unrelated notebook must not redirect a suite.
    for key in ("TOPIC04_DATA_DIR", "TOPIC04_CHECKPOINT_DIR", "TOPIC04_OUTPUT_DIR",
                "TOPIC04_WEEK8B_OUTPUT_DIR", "GEMINI_API_KEY"):
        env.pop(key, None)
    if suite == "nfuq":
        env["TOPIC04_DATA_DIR"] = str(ROOT / "build/nfuq")
        env["TOPIC04_CHECKPOINT_DIR"] = str(BUILD / "nfuq/full")
    elif suite == "week8b":
        env["TOPIC04_DATA_DIR"] = str(ROOT / "data/lab_metadata")
        env["TOPIC04_WEEK8B_OUTPUT_DIR"] = str(BUILD / "week8b")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(key, "2")
    output = BUILD / "notebooks"
    output.mkdir(parents=True, exist_ok=True)
    for name in config["notebooks"]:
        print(f"[{suite}] {name}", flush=True)
        book = nbformat.read(HERE / name, as_version=4)
        executor = NotebookClient(book, timeout=3600, kernel_name="python3", record_timing=False)
        # Pass the environment to the kernel without changing the caller's shell.
        executor.execute(cwd=str(HERE), env=env)
        nbformat.validate(book)
        nbformat.write(book, output / name)
    if module := config.get("fusion_module"):
        subprocess.run([sys.executable, "-m", module], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=[*SUITES, "all"])
    args = parser.parse_args()
    selected = list(SUITES) if args.suite == "all" else [args.suite]
    for name in selected:
        check_inputs(name)
    for name in selected:
        run(name)
    if args.suite == "all":
        subprocess.run([sys.executable, str(HERE / "summarize.py")], cwd=ROOT, check=True)
