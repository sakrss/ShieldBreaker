import json

import pytest

from shieldbreaker.analysis.paper_audit import rq2_summary, table_i_summary
from shieldbreaker.cli import main
from shieldbreaker.traces import write_jsonl


def test_table_i_counts_candidates_and_traces_at_different_levels():
    proposed = {"product": "Falcon", "method": "proposed"}
    random = {"product": "Falcon", "method": "random"}
    inventory = [
        {**proposed, "candidate_id": "a"},
        {**proposed, "candidate_id": "b"},
        {**proposed, "candidate_id": "inactive"},
        {**random, "candidate_id": "a"},
    ]
    matches = [
        {**proposed, "candidate_id": "a", "trace_id": "1", "overlap": True},
        {**proposed, "candidate_id": "b", "trace_id": "1", "overlap": True},
        {**proposed, "candidate_id": "b", "trace_id": "2", "overlap": False},
    ]
    summary = table_i_summary(inventory, matches)
    proposed_row, random_row = summary["rows"]
    assert proposed_row["activated_candidates"] == 2
    assert proposed_row["total_candidates"] == 3
    assert proposed_row["eligible_traces"] == 2
    assert proposed_row["overlapping_traces"] == 1
    assert proposed_row["conditional_cooccurrence_rate"] == 0.5
    assert random_row["conditional_cooccurrence_rate"] is None
    assert len(summary["missing_groups"]) == 4
    assert not summary["matches_published"]


def test_table_i_rejects_ambiguous_matches():
    candidate = {"product": "Elastic", "method": "random", "candidate_id": "a"}
    match = {**candidate, "trace_id": "t", "overlap": False}
    with pytest.raises(ValueError, match="Duplicate candidate/trace pair"):
        table_i_summary([candidate], [match, match])
    with pytest.raises(ValueError, match="Unknown candidate"):
        table_i_summary([candidate], [{**match, "candidate_id": "unknown"}])
    with pytest.raises(ValueError, match="JSON boolean"):
        table_i_summary([candidate], [{**match, "overlap": "false"}])


def test_rq2_cli_tallies_the_supplied_cases(tmp_path, capsys):
    cases = [
        {"case_id": "one", "rating": "high"},
        {"case_id": "two", "rating": "medium"},
    ]
    path = tmp_path / "ratings.jsonl"
    write_jsonl(path, cases)
    main(["audit-paper", "rq2", "--ratings", str(path)])
    output = json.loads(capsys.readouterr().out)
    assert output["cases"] == 2
    assert output["ratings"]["high"] == {"count": 1, "fraction": 0.5}
    assert output["ratings"]["low"] == {"count": 0, "fraction": 0.0}
    assert not output["matches_published"]
    with pytest.raises(ValueError, match="Duplicate case"):
        rq2_summary([*cases, cases[0]])
