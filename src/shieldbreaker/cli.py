"""Executable paper-aligned analysis and synthetic validation."""

import argparse
import json
from shieldbreaker.config import AnalysisConfig


def main(argv=None):
    parser = argparse.ArgumentParser(prog="shieldbreaker")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "analyze",
        help="Run baseline calibration, localization, semantics import, and recurrence",
    )
    run.add_argument("--manifest", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--model", choices=["ngram", "gpt2", "lstm"], default="gpt2")
    run.add_argument("--model-path")
    run.add_argument(
        "--inventory", help="Optional external record-level candidate inventory"
    )
    run.add_argument("--device")
    export = sub.add_parser(
        "semantic-requests",
        help="Export fixed GPT-5.4 requests; makes no external API calls",
    )
    export.add_argument("--manifest", required=True)
    export.add_argument("--output-dir", required=True)
    export.add_argument(
        "--prompt-file", help="Optional UTF-8 prompt to preserve verbatim"
    )
    reconstruct = sub.add_parser(
        "semantic-reconstruct",
        help="Submit stimulus logs to GPT-5.4 and write an annotated manifest",
    )
    reconstruct.add_argument("--manifest", required=True)
    reconstruct.add_argument(
        "--output-dir", required=True, help="New directory for this run"
    )
    reconstruct.add_argument(
        "--prompt-file", help="Optional UTF-8 prompt to preserve verbatim"
    )
    sim = sub.add_parser(
        "simulate",
        help="Run abstract synthetic experiments, not commercial EDR executions",
    )
    sim.add_argument(
        "study",
        choices=[
            "component",
            "connected",
            "discrimination",
            "confirmation",
            "adaptation",
            "all",
        ],
    )
    sim.add_argument("--output-dir", required=True)
    audit = sub.add_parser("audit-paper", help="Recompute results from supplied study records")
    audits = audit.add_subparsers(dest="result", required=True)
    table_i = audits.add_parser("table-i", help="Recompute Table I from de-identified records")
    table_i.add_argument("--inventory", required=True, help="Candidate inventory JSONL")
    table_i.add_argument("--matches", required=True, help="Held-out candidate/trace matches JSONL")
    rq2 = audits.add_parser("rq2", help="Recompute RQ2 from human assessment records")
    rq2.add_argument("--ratings", required=True, help="Case-level final human ratings JSONL")
    args = parser.parse_args(argv)
    if args.command == "analyze":
        from shieldbreaker.pipeline import run_analysis

        print(
            json.dumps(
                run_analysis(
                    args.manifest,
                    args.output_dir,
                    args.model,
                    args.model_path,
                    AnalysisConfig(),
                    args.device,
                    args.inventory,
                ),
                indent=2,
            )
        )
    elif args.command == "semantic-requests":
        from shieldbreaker.pipeline import export_semantic_requests

        export_semantic_requests(args.manifest, args.output_dir, args.prompt_file)
    elif args.command == "semantic-reconstruct":
        from shieldbreaker.pipeline import reconstruct_manifest

        print(reconstruct_manifest(args.manifest, args.output_dir, args.prompt_file))
    elif args.command == "audit-paper":
        from shieldbreaker.analysis.paper_audit import rq2_summary, table_i_summary
        from shieldbreaker.traces import read_records

        try:
            if args.result == "table-i":
                summary = table_i_summary(
                    read_records(args.inventory), read_records(args.matches)
                )
            else:
                summary = rq2_summary(read_records(args.ratings))
        except (OSError, ValueError) as error:
            audit.error(str(error))
        print(json.dumps(summary, indent=2))
    else:
        from shieldbreaker.experiments.run import run_studies

        run_studies(args.study, args.output_dir)


if __name__ == "__main__":
    main()
