"""Command-line entry point for the first-week demo and final evaluation."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform


from a1.clean import run_clean
from a1.evaluate import run_evaluation
from a1.model import read_minutes, write_models


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_run(manifest_path, config_path, config, output_dir):
    paths = [manifest_path, config_path, Path("pyproject.toml"), Path("uv.lock"),
             *sorted(Path("a1").glob("*.py"))]
    metadata = {
        "python": platform.python_version(),
        "packages": {package: version(package) for package in ("numpy", "pandas", "scipy", "matplotlib")},
        "sha256": {str(path): digest(path) for path in paths},
        "config": config,
        "artifacts": {name: digest(output_dir / name) for name in
                      ("telemetry_minutes.csv", "data_audit.json", "telemetry_seconds.csv.gz")},
        "randomness": "none",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    week1 = commands.add_parser("week1", help="reproduce the Atlas-B Figure 3(h) demo")
    week1.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/raw")
    week1.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    week1.add_argument("--fetch", action="store_true", help="download any missing pinned inputs")
    for name in ("clean", "fit", "evaluate", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=Path("data/experiment_config.json"))
        command.add_argument("--output-dir", type=Path, default=Path("outputs/model"))
        if name in ("clean", "run"):
            command.add_argument("--manifest", type=Path, default=Path("data/model_sources.json"))
            command.add_argument("--data-dir", type=Path, default=Path("data/raw"))
            command.add_argument("--fetch", action="store_true", help="download any missing pinned inputs")
    args = parser.parse_args(argv)
    if args.command == "week1":
        from a1.plot import run_week1
        run_week1(args.data_dir, args.output_dir, args.fetch)
        return

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.command in ("clean", "run"):
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        run_clean(manifest, config, args.data_dir, args.output_dir, args.fetch)
        record_run(args.manifest, args.config, config, args.output_dir)
    if args.command in ("fit", "evaluate", "run"):
        recorded = json.loads((args.output_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if recorded["config"] != config:
            raise ValueError("Configuration changed. Rerun the clean stage with this config.")
        artifacts = recorded.get("artifacts", {})
        if not artifacts or any(digest(Path(path)) != sha for path, sha in recorded["sha256"].items()):
            parser.error("Inputs or code changed. Run a1 run to rebuild.")
        for name, sha in artifacts.items():
            if name != "models.json" and digest(args.output_dir / name) != sha:
                parser.error(f"{name} changed. Run a1 run to rebuild.")
        minutes = read_minutes(args.output_dir)
        model_path = args.output_dir / "models.json"
    if args.command in ("fit", "run"):
        write_models(minutes, config, args.output_dir)
        artifacts["models.json"] = digest(model_path)
        (args.output_dir / "run_manifest.json").write_text(json.dumps(recorded, indent=2) + "\n")
    if args.command in ("evaluate", "run"):
        if not model_path.exists() or artifacts.get("models.json") != digest(model_path):
            parser.error("Run a1 fit with the current cleaned data before evaluate.")
        run_evaluation(minutes, config, args.output_dir)


if __name__ == "__main__":
    main()
