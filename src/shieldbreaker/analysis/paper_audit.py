"""Recompute manuscript summaries from supplied, de-identified records."""

from collections import defaultdict

from shieldbreaker.analysis.evaluation import semantic_assessment_summary


# Published Table I values in order: activated, total, eligible, overlapping.
TABLE_I = {
    ("Falcon", "proposed"): (17, 25, 705, 686),
    ("Falcon", "random"): (78, 162, 823, 112),
    ("Kaspersky", "proposed"): (18, 28, 619, 556),
    ("Kaspersky", "random"): (104, 191, 848, 143),
    ("Elastic", "proposed"): (18, 33, 535, 492),
    ("Elastic", "random"): (85, 173, 741, 91),
}
RQ2 = {"high": 40, "medium": 9, "low": 1}
TABLE_I_FIELDS = (
    "activated_candidates",
    "total_candidates",
    "eligible_traces",
    "overlapping_traces",
)


def identifier(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def table_i_group(row):
    group = identifier(row, "product"), identifier(row, "method")
    if group not in TABLE_I:
        raise ValueError("Expected a Table I product and a proposed or random method")
    return group


def table_i_summary(inventory, matches):
    """Count distinct candidates and traces using recorded held-out matches."""
    candidates = defaultdict(set)
    for row in inventory:
        group = table_i_group(row)
        candidate = identifier(row, "candidate_id")
        if candidate in candidates[group]:
            raise ValueError(f"Duplicate candidate {candidate!r} in {group}")
        candidates[group].add(candidate)
    if not candidates:
        raise ValueError("Expected a nonempty Table I candidate inventory")

    activated, eligible, overlapping = defaultdict(set), defaultdict(set), defaultdict(set)
    seen = set()
    for row in matches:
        group = table_i_group(row)
        candidate = identifier(row, "candidate_id")
        trace = identifier(row, "trace_id")
        if candidate not in candidates.get(group, ()):
            raise ValueError(f"Unknown candidate {candidate!r} in {group}")
        key = group, candidate, trace
        if key in seen:
            raise ValueError(
                f"Duplicate candidate/trace pair {candidate!r}, {trace!r} in {group}"
            )
        seen.add(key)
        overlap = row.get("overlap")
        if type(overlap) is not bool:
            raise ValueError("overlap must be a JSON boolean")
        activated[group].add(candidate)
        eligible[group].add(trace)
        if overlap:
            overlapping[group].add(trace)

    rows, missing = [], []
    for group, published in TABLE_I.items():
        product, method = group
        if group not in candidates:
            missing.append({"product": product, "method": method})
            continue
        counts = (
            len(activated[group]),
            len(candidates[group]),
            len(eligible[group]),
            len(overlapping[group]),
        )
        rate = counts[3] / counts[2] if counts[2] else None
        rows.append(
            {
                "product": product,
                "method": method,
                **dict(zip(TABLE_I_FIELDS, counts)),
                "conditional_cooccurrence_rate": rate,
                "published_counts": dict(zip(TABLE_I_FIELDS, published)),
                "matches_published": counts == published,
            }
        )
    return {
        "rows": rows,
        "missing_groups": missing,
        "matches_published": not missing and all(row["matches_published"] for row in rows),
    }


def rq2_summary(cases):
    """Count one final human confidence rating per evaluated case."""
    ratings = {}
    for row in cases:
        case = identifier(row, "case_id")
        if case in ratings:
            raise ValueError(f"Duplicate case {case!r}")
        rating = row.get("rating")
        if not isinstance(rating, str) or rating not in RQ2:
            raise ValueError("rating must be high, medium, or low")
        ratings[case] = rating
    if not ratings:
        raise ValueError("Expected a nonempty RQ2 case ledger")
    summary = semantic_assessment_summary(list(ratings.values()))
    counts = {rating: data["count"] for rating, data in summary.items()}
    return {
        "cases": len(ratings),
        "ratings": summary,
        "published_counts": RQ2,
        "matches_published": counts == RQ2,
    }
