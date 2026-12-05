"""Block 3.3 — 5-bucket MECE failure breakdown of the dev-baseline run.

Every FAILED trial (final attempt status 'fail' or 'error') gets exactly ONE bucket: the first rule that fires.

  5a Harness / Infra Error        status == 'error' OR termination_reason in {'infra_error', 'max_turns'}
  4 Simulator / Ambiguity Breakdown   audit.sim_drift_evidence(...) fires OR audit.has_uncertainty(...)
  2 Tool Schema / Arg Error       a WRITE tool call returned "Error: ..." and no LATER call to the same tool name
                                  succeeded (the agent never recovered)
  1 Policy / Reasoning Violation  replaying the successful write calls in order on a fresh env, at least one
                                  violates policy_rules.check_action (evaluated on the DB *before* that call)
  5b Harness / Infra Error        some TOOL message contains "[truncated by harness]" AND the trajectory has no
                                  successful write call (the agent never saw the data it needed)
  3 Context / State Tracking Loss  the agent performed FEWER successful write calls than the golden answer has,
                                  or wrote to an order that no golden action touches
  Other                           none of the above (should stay < 15 %)

Evaluation order: 5a -> 4 -> 2 -> 1 -> 5b -> 3 -> Other (MECE by construction).
"""
from __future__ import annotations

from collections import Counter

from benchmarks.tau2_bench_lite import RetailEnv, WRITE_TOOLS, load_fresh_db

from . import audit
from .common import FAILURE_BUCKETS, OTHER_BUCKET, tool_calls_with_results
from .ofat import final_attempts
from .policy_rules import check_action

TRUNC = "[truncated by harness]"


def classify_failure(rec: dict, task: dict, rules: dict, fresh_db: dict | None = None) -> tuple[str, str]:
    """Return (bucket, evidence) for ONE failed final attempt."""
    fresh_db = fresh_db or load_fresh_db()
    calls = tool_calls_with_results(rec)
    good_writes = audit.successful_write_calls(rec)
    reason = rec.get("termination_reason")
    if rec["status"] == "error" or reason in {"infra_error", "max_turns"}:
        return FAILURE_BUCKETS[4], f"status={rec['status']}, termination={reason}"
    drift = audit.sim_drift_evidence(rec, task, fresh_db, rules)
    if drift:
        return FAILURE_BUCKETS[3], drift
    if audit.has_uncertainty(rec, rules):
        return FAILURE_BUCKETS[3], "User expressed uncertainty about the request."
    recovered_tools = set()
    for call, result in reversed(calls):
        name = call["name"]
        if name not in WRITE_TOOLS or not result:
            continue
        if result.startswith("Error:"):
            if name not in recovered_tools:
                return FAILURE_BUCKETS[1], f"{name} did not recover: {result}"
        elif not result.startswith("Error"):
            recovered_tools.add(name)
    from copy import deepcopy

    env = RetailEnv(db=deepcopy(fresh_db))
    for call in good_writes:
        name, args = call["name"], call["arguments"]
        violations = check_action(env.db, name, args)
        if violations:
            rules_hit = ", ".join(violations)
            return FAILURE_BUCKETS[0], f"{name} on {args.get('order_id')} violates {rules_hit}"
        env.call(name, args)
    if not good_writes and any(
        message["role"] == "tool" and TRUNC in (message.get("content") or "")
        for message in rec["messages"]
    ):
        return FAILURE_BUCKETS[4], f"Tool output contains {TRUNC} and no write succeeded."

    golden = task["golden_actions"]
    if len(good_writes) < len(golden):
        return FAILURE_BUCKETS[2], f"{len(good_writes)} successful writes; expected {len(golden)}."
    golden_orders = {action["arguments"].get("order_id") for action in golden}
    for call in good_writes:
        order = call["arguments"].get("order_id")
        if order not in golden_orders:
            return FAILURE_BUCKETS[2], f"Wrote to order {order}, outside the golden actions."
    return OTHER_BUCKET, "Strict end state differs and none of the failure rules matched."


def failure_breakdown(records: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """One row per failed trial, sorted by (task_id, trial): task_id, trial, attempt, status, bucket, evidence."""
    fresh = load_fresh_db()
    rows = []
    for (tid, trial), r in sorted(final_attempts(records).items()):
        if r["status"] == "pass":
            continue
        bucket, ev = classify_failure(r, tasks[tid], rules, fresh)
        rows.append({"task_id": tid, "trial": trial, "attempt": r["attempt"], "status": r["status"],
                     "bucket": bucket, "evidence": ev})
    return rows


def prioritise(rows: list[dict], leverage: dict[str, float]) -> list[dict]:
    """Frequency x Fix-Leverage matrix. One row per bucket in FAILURE_BUCKETS + [OTHER_BUCKET] with keys
    bucket, count, share (= count / total failures, round 4), leverage, priority_score (= share * leverage,
    round 4), rank (1 = highest score; ties broken by higher count, then bucket name). Sorted by rank."""
    counts = Counter(row["bucket"] for row in rows)
    total = len(rows)
    ranked = []
    for bucket in [*FAILURE_BUCKETS, OTHER_BUCKET]:
        count = counts[bucket]
        share = count / total if total else 0.0
        fix_leverage = leverage[bucket]
        ranked.append(dict(bucket=bucket, count=count, share=round(share, 4),
                           leverage=fix_leverage, priority_score=round(share * fix_leverage, 4)))
    ranked.sort(key=lambda row: (-row["priority_score"], -row["count"], row["bucket"]))
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    return ranked
