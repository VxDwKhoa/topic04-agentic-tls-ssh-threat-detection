"""Container entry points for the same project modules used on the host."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile

MODEL = Path("/models/release.joblib")


def output_directory(task):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = Path("/output") / f"{task}_{stamp}"
    path.mkdir()
    print(f"Output: {path}")
    return path


def main(task, args):
    Path.home().mkdir(parents=True, exist_ok=True)
    if task == "test":
        os.execv(sys.executable, [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", *args])

    if task in ("train", "evaluate"):
        if args:
            raise SystemExit(f"{task} takes no additional arguments")
        out = output_directory(task)
        if task == "evaluate":
            from src.evaluation.release_experiments import run
            run(out)
        else:
            from src.evaluation.final_demo import run
            run(out)
            # Publish only a completely written checkpoint to concurrent readers.
            with NamedTemporaryFile(dir=MODEL.parent, delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                shutil.copyfile(out / MODEL.name, staged)
                staged.replace(MODEL)
            finally:
                staged.unlink(missing_ok=True)
            print(f"Checkpoint: {MODEL}")
        return 0

    if task not in ("demo", "inference", "gemini"):
        raise SystemExit("Expected train, demo, inference, gemini, evaluate or test")
    from src.response.demo_end_to_end import build_arg_parser, main as analyze
    parser = build_arg_parser()
    defaults = []
    if task == "demo":
        defaults = ["--zeek-dir", "/app/examples/zeek", "--max-incidents", "0"]
    if task == "gemini":
        defaults = ["--llm-model", "gemini-3.6-flash", "--llm-language", "vi", "--llm-timeout", "90"]
    options = parser.parse_args([*defaults, *args])
    if not (options.zeek_dir or options.pcap):
        parser.error("Specify --zeek-dir /input/zeek or --pcap /input/pcap/<file>")
    if options.zeek_checkpoint or options.export_dir:
        parser.error("Compose uses /models/release.joblib and a new directory under /output")
    if not MODEL.is_file():
        raise SystemExit("Missing /models/release.joblib. Run docker compose run --rm train first.")
    provider = "gemini" if task == "gemini" else "offline"
    return analyze([*defaults, *args, "--llm-provider", provider, "--zeek-checkpoint", str(MODEL),
                    "--export-dir", str(output_directory(task))])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
