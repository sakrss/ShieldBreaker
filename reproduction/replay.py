"""Run the archived synthetic scripts in a separate output directory."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parent
PROGRAMS = (
    "simulate_validation.py",
    "iterate_experiments.py",
    "advanced_validation.py",
    "corrected_controls.py",
    "certified_response_experiment.py",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(output_dir):
    index = json.loads((ROOT / "provenance.json").read_text(encoding="utf-8"))
    reference = ROOT / "reference-records.zip"
    if sha256(reference) != index["reference_archive_sha256"]:
        raise ValueError("Reference archive checksum mismatch")
    for name, digest in index["source_scripts_sha256"].items():
        if sha256(ROOT / "scripts" / name) != digest:
            raise ValueError(f"Archived script checksum mismatch: {name}")
    with zipfile.ZipFile(reference) as archive:
        for name, digest in index["reference_csv_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Archived CSV checksum mismatch: {name}")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in index["source_scripts_sha256"]:
        shutil.copyfile(ROOT / "scripts" / name, output_dir / name)
    for program in PROGRAMS:
        print(f"Running {program}", flush=True)
        with (output_dir / f"{program}.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, program],
                cwd=output_dir,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    run_index = json.loads((output_dir / "corrected_data/latest.json").read_text())
    actual_run = f"corrected_data/{run_index['run']}"
    results = {}
    for name, expected in index["reference_csv_sha256"].items():
        actual_path = name.replace(index["reference_corrected_run"], actual_run, 1)
        path = output_dir / actual_path
        actual = sha256(path) if path.is_file() else None
        results[name] = {
            "output": actual_path,
            "sha256": actual,
            "match": actual == expected,
        }
    import numpy
    import scipy

    report = {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "reference_archive_sha256": index["reference_archive_sha256"],
        "csv_match_count": sum(row["match"] for row in results.values()),
        "csv_expected_count": len(results),
        "csv": results,
    }
    (output_dir / "replay-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if report["csv_match_count"] != report["csv_expected_count"]:
        raise SystemExit("Some CSV hashes differ. See replay-report.json.")
    print(f"All {len(results)} CSV hashes match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New output directory"
    )
    replay(parser.parse_args().output_dir)
