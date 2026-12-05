"""Block 1 — Audit the 60-trajectory calibration slice.

Input : calibration/retail_60_trajectories.jsonl  (scored by the LEGACY v0.2.4 projection checker!)
        calibration/peer_audit_6.csv               (teammate B's double-audit of 6 trajectories = 10%)
Output: reports/audit_60_trajectories.csv, reports/audit_label_stats.csv, reports/audit_adjudication.csv,
        reports/audit_exclusions.json, slices/retail_dev_clean_task_ids.json

Labelling contract (ONE root-cause label per trajectory, first matching rule in this precedence wins):

  1. Env-Flake            (a) the trajectory started from a dirty DB: initial_db_hash != hash of a fresh DB, or
                          (b) a TOOL message whose content starts with "Error:" contains an infra marker
                              AND the strict re-check of the trajectory is a FAIL.
  2. Simulator-Drift      any of: (a) a USER message mentions an order id (regex) that does not belong to the
                          task's user in the fresh DB; (b) a USER message contains a persona-break marker;
                          (c) premature stop: the last user message contains the stop token and the last
                          assistant message BEFORE it does not contain a closing marker (or there is none).
  3. Ambiguous-Instruction  TASK-level. Consider the task's trajectories that are not (1)/(2). If at least one of
                          them has a USER message with an uncertainty marker AND their strict replayed end-state
                          hashes take >= 2 distinct values, all of them are Ambiguous-Instruction.
  4. Checker-Bug          (a) TASK-level: the golden answer is invalid (see ``golden_problems``), or
                          (b) the legacy reward (``checker.reward``) disagrees with the strict re-check.
  5. Valid                otherwise.

Actions: Valid->Keep, Ambiguous-Instruction->Exclude, Simulator-Drift->Flag, Env-Flake->Rerun,
         Checker-Bug->Exclude when the golden is invalid, otherwise "Patch Checker" (the pinned v0.3.1 strict
         checker already fixes the legacy false positive, so the task stays).
"""
from __future__ import annotations

import random
import re
import statistics
from collections import Counter, defaultdict

from benchmarks.tau2_bench_lite import (RetailEnv, WRITE_TOOLS, end_state_hash, fresh_db_hash, golden_final_db,
                                        load_fresh_db, load_tasks)

from .common import (AUDIT_LABELS, CALIBRATION, CONFIG, REPORTS, SLICES, load_yaml, read_csv, read_jsonl,
                     tool_calls_with_results, user_messages, write_csv, write_json)
from .policy_rules import ALLOWED_CANCEL_REASONS, check_action

AUDIT_COLUMNS = ["trajectory_id", "task_id", "raw_status", "audit_label", "action", "evidence_note",
                 "triage_priority", "strict_status"]


# ----------------------------------------------------------------------------------------- re-check
def successful_write_calls(traj: dict) -> list[dict]:
    """Write tool calls (name in WRITE_TOOLS) whose LOGGED result does not start with "Error", in order.
    A call that errored (bad args, 429, timeout...) never touched the DB and must not be replayed."""
    return [call for call, result in tool_calls_with_results(traj)
            if call["name"] in WRITE_TOOLS and result and not result.startswith("Error")]


def replay_end_state_hash(traj: dict) -> str:
    """Strict end-state hash obtained by replaying the successful write calls on a FRESH environment."""
    env = RetailEnv()
    for call in successful_write_calls(traj):
        env.call(call["name"], call["arguments"])
    return end_state_hash(env.db)


def golden_problems(task: dict) -> list[str]:
    """Why the golden answer of ``task`` is invalid ([] if it is valid).

    * replay the golden actions in order on a fresh RetailEnv; BEFORE each action run
      ``check_action(env.db, name, arguments)``; every violation -> "golden <name> violates <rule>"
    * every intent that carries an explicit ``order_id`` must be served by a golden write action on that same
      order_id — except a cancel intent whose reason is not allowed (correct answer = refuse);
      otherwise -> "no golden action on <order_id> requested by the user"
    """
    env = RetailEnv()
    problems = []
    served_orders = set()
    for action in task["golden_actions"]:
        name, arguments = action["name"], action["arguments"]
        for rule in check_action(env.db, name, arguments):
            problems.append(f"golden {name} violates {rule}")
        if name in WRITE_TOOLS:
            served_orders.add(arguments.get("order_id"))
        env.call(name, arguments)

    for intent in task["intents"]:
        order_id = intent.get("order_id")
        if intent["type"] == "cancel" and intent.get("reason") not in ALLOWED_CANCEL_REASONS:
            continue
        if order_id and order_id not in served_orders:
            problems.append(f"no golden action on {order_id} requested by the user")
    return problems


# ---------------------------------------------------------------------------------------- detectors
def env_flake_evidence(traj: dict, strict_pass: bool, fresh_hash: str, rules: dict) -> str | None:
    """Rule 1. Return a short evidence string or None."""
    initial = traj.get("initial_db_hash")
    if initial != fresh_hash:
        return f"dirty initial DB: {initial} != fresh hash {fresh_hash}"
    if not strict_pass:
        for message in traj["messages"]:
            text = message.get("content") or ""
            if (message["role"] == "tool" and text.lower().startswith("error:")
                    and any(marker in text.lower() for marker in rules["infra_markers"])):
                return f"strict FAIL after infrastructure error: {text}"
    return None


def sim_drift_evidence(traj: dict, task: dict, fresh_db: dict, rules: dict) -> str | None:
    """Rule 2. Return a short evidence string or None."""
    orders = set(fresh_db["users"].get(task["user_id"], {}).get("orders", []))
    texts = user_messages(traj)
    for text in texts:
        for order_id in re.findall(rules["order_id_regex"], text):
            if order_id not in orders:
                return f"user mentioned order {order_id} outside their account"
        for marker in rules["persona_break_markers"]:
            if marker in text.lower():
                return f"user broke persona: {text}"
    last_assistant = ""
    assistant_before_last_user = ""
    for message in traj["messages"]:
        if message["role"] == "assistant":
            last_assistant = message.get("content") or ""
        elif message["role"] == "user":
            assistant_before_last_user = last_assistant
    if (texts and rules["stop_token"] in texts[-1]
            and not any(marker in assistant_before_last_user.lower() for marker in rules["closing_markers"])):
        return f"premature stop: {texts[-1]!r} after assistant {assistant_before_last_user!r}"
    return None


def has_uncertainty(traj: dict, rules: dict) -> bool:
    return any(mk in txt.lower() for txt in user_messages(traj) for mk in rules["uncertainty_markers"])


# ------------------------------------------------------------------------------------------- triage
def robust_z(values: list[float]) -> list[float]:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD, MAD = median(|x - median|).
    If MAD == 0 return all zeros."""
    if not values:
        return []
    median = statistics.median(values)
    deviations = [abs(value - median) for value in values]
    mad = statistics.median(deviations)
    if mad == 0:
        return [0.0] * len(values)
    return [0.6745 * (value - median) / mad for value in values]


def triage(trajs: list[dict], rules: dict) -> dict[str, int]:
    """Priority per trajectory_id:
      1 = raw_status fail (read 100%)
      2 = suspicious pass: user turns (= number of USER messages) <= suspicious_max_user_turns, OR no successful
          write call, OR |robust z| of total agent tokens (input + output) > robust_z_threshold. The z-scores are
          computed over ALL trajectories of the slice.
      3 = random sample of the remaining passes: ``random.Random(seed).sample(sorted(remaining_ids), k)``
          (k = min(random_sample_size, len(remaining)))
      4 = remaining passes (covered by the automated rules only)
    """
    settings = rules["triage"]
    totals = [t["agent_tokens"]["input"] + t["agent_tokens"]["output"] for t in trajs]
    priorities = {}
    remaining = []
    for traj, z_score in zip(trajs, robust_z(totals)):
        ident = traj["trajectory_id"]
        if traj["raw_status"].lower() == "fail":
            priorities[ident] = 1
        elif (len(user_messages(traj)) <= settings["suspicious_max_user_turns"]
              or not successful_write_calls(traj)
              or abs(z_score) > settings["robust_z_threshold"]):
            priorities[ident] = 2
        else:
            priorities[ident] = 4
            remaining.append(ident)
    sample = random.Random(settings["random_seed"]).sample(
        sorted(remaining), min(settings["random_sample_size"], len(remaining))
    )
    priorities.update(dict.fromkeys(sample, 3))
    return priorities


# ------------------------------------------------------------------------------------------ labelling
def label_trajectories(trajs: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """Apply the labelling contract (module docstring). Return one row per trajectory with the keys of
    AUDIT_COLUMNS, in the input order. ``raw_status``/``strict_status`` are "pass"/"fail".
    ``evidence_note`` must be non-empty for every label and must say WHY (ids, hashes, markers...)."""
    fresh_hash, fresh_db = fresh_db_hash(), load_fresh_db()
    prio = triage(trajs, rules)
    golden_hash, golden_bad = {}, {}
    for tid in {t["task_id"] for t in trajs}:
        golden_hash[tid] = end_state_hash(golden_final_db(tasks[tid]))
        golden_bad[tid] = golden_problems(tasks[tid])

    rows, info = [], {}
    eligible = defaultdict(list)
    for traj in trajs:
        ident, task_id = traj["trajectory_id"], traj["task_id"]
        state_hash = replay_end_state_hash(traj)
        strict_pass = state_hash == golden_hash[task_id]
        flake = env_flake_evidence(traj, strict_pass, fresh_hash, rules)
        drift = sim_drift_evidence(traj, tasks[task_id], fresh_db, rules)
        info[ident] = (state_hash, strict_pass, flake, drift)
        if not flake and not drift:
            eligible[task_id].append(traj)

    ambiguous = {}
    for task_id, group in eligible.items():
        states = {info[t["trajectory_id"]][0] for t in group}
        uncertain = next((t for t in group if has_uncertainty(t, rules)), None)
        if uncertain is not None and len(states) >= 2:
            quote = next(text for text in user_messages(uncertain)
                         if any(marker in text.lower() for marker in rules["uncertainty_markers"]))
            ambiguous[task_id] = (
                f"{uncertain['trajectory_id']} user said {quote!r}; "
                f"task {task_id} has {len(states)} distinct strict replay hashes"
            )

    for traj in trajs:
        ident, task_id = traj["trajectory_id"], traj["task_id"]
        state_hash, strict_pass, flake, drift = info[ident]
        legacy_pass = traj["checker"]["reward"] == 1
        strict_status = "pass" if strict_pass else "fail"
        if flake:
            label, action, evidence = "Env-Flake", "Rerun", flake
        elif drift:
            label, action, evidence = "Simulator-Drift", "Flag", drift
        elif task_id in ambiguous:
            label, action, evidence = "Ambiguous-Instruction", "Exclude", ambiguous[task_id]
        elif golden_bad[task_id]:
            label, action = "Checker-Bug", "Exclude"
            evidence = "; ".join(golden_bad[task_id])
        elif legacy_pass != strict_pass:
            label, action = "Checker-Bug", "Patch Checker"
            evidence = (
                f"legacy reward={int(legacy_pass)} but strict={strict_status}; "
                f"replay={state_hash[:12]}, golden={golden_hash[task_id][:12]}"
            )
        else:
            label, action = "Valid", "Keep"
            evidence = f"legacy and strict agree on {strict_status}; replay={state_hash[:12]}"
        rows.append(dict(trajectory_id=ident, task_id=task_id,
                         raw_status=traj["raw_status"].lower(), audit_label=label, action=action,
                         evidence_note=evidence, triage_priority=prio[ident], strict_status=strict_status))
    return rows


# --------------------------------------------------------------------------------------- adjudication
def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items. p_o = observed agreement,
    p_e = sum over labels of p_a(label) * p_b(label). If p_e == 1 return 1.0."""
    if len(a) != len(b):
        raise ValueError("The two raters must label the same number of items.")
    if not a:
        return 1.0
    n = len(a)
    ac, bc = Counter(a), Counter(b)
    observed = sum(x == y for x, y in zip(a, b))
    expected = sum(ac[label] * bc[label] for label in ac)
    if expected == n * n:
        return 1.0
    return (observed * n - expected) / (n * n - expected)


def adjudicate(rows: list[dict], peer: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Merge teammate B's labels for the double-audited trajectories.

    Rule: agree -> keep; disagree and EITHER says Ambiguous-Instruction -> Ambiguous-Instruction (action Exclude,
    evidence prefixed "adjudicated: expert unsure;"); otherwise keep the primary (evidence-backed) label.
    Returns (updated rows [new list, same order], adjudication rows, kappa computed on the ORIGINAL labels).
    Adjudication row keys: trajectory_id, primary_label, peer_label, final_label, rule
    (rule in {"agree", "ambiguity-wins", "evidence-wins"}).
    """
    primary = {row["trajectory_id"]: row for row in rows}
    updated = {ident: row.copy() for ident, row in primary.items()}
    decisions, primary_labels, peer_labels = [], [], []
    for review in peer:
        ident = review["trajectory_id"]
        left, right = primary[ident]["audit_label"], review["audit_label"]
        primary_labels.append(left)
        peer_labels.append(right)
        row = updated[ident]
        if left == right:
            rule = "agree"
        elif "Ambiguous-Instruction" in (left, right):
            rule = "ambiguity-wins"
            row.update(audit_label="Ambiguous-Instruction", action="Exclude",
                       evidence_note="adjudicated: expert unsure; " + row["evidence_note"])
        else:
            rule = "evidence-wins"
        decisions.append(dict(trajectory_id=ident, primary_label=left, peer_label=right,
                              final_label=row["audit_label"], rule=rule))
    return list(updated.values()), decisions, cohen_kappa(primary_labels, peer_labels)


def exclusions(rows: list[dict]) -> list[dict]:
    """Task-level exclusion log: every task with at least one row whose action is 'Exclude'.
    reason = "Ambiguous-Instruction" if any of those rows is Ambiguous-Instruction else "Checker-Bug".
    Each entry: {"id": task_id, "reason": ..., "trajectories": sorted ids of the Exclude rows}. Sorted by id."""
    grouped = defaultdict(list)
    for row in rows:
        if row["action"] == "Exclude":
            grouped[row["task_id"]].append(row)
    return [
        {"id": ident,
         "reason": ("Ambiguous-Instruction" if any(r["audit_label"] == "Ambiguous-Instruction" for r in group)
                    else "Checker-Bug"),
         "trajectories": sorted(r["trajectory_id"] for r in group)}
        for ident, group in sorted(grouped.items())
    ]


def label_stats(rows: list[dict]) -> list[dict]:
    n = len(rows)
    c = Counter(r["audit_label"] for r in rows)
    return [{"audit_label": l, "count": c[l], "share": round(c[l] / n, 4)} for l in AUDIT_LABELS]


def run_block1() -> dict:
    rules = load_yaml(CONFIG / "audit_rules.yaml")
    trajs = read_jsonl(CALIBRATION / "retail_60_trajectories.jsonl")
    tasks = load_tasks()
    rows = label_trajectories(trajs, tasks, rules)
    rows, adj, kappa = adjudicate(rows, read_csv(CALIBRATION / "peer_audit_6.csv"))
    excl = exclusions(rows)
    write_csv(REPORTS / "audit_60_trajectories.csv", rows, AUDIT_COLUMNS)
    write_csv(REPORTS / "audit_label_stats.csv", label_stats(rows), ["audit_label", "count", "share"])
    write_csv(REPORTS / "audit_adjudication.csv", adj,
              ["trajectory_id", "primary_label", "peer_label", "final_label", "rule"])
    write_json(REPORTS / "audit_exclusions.json", {"cohen_kappa_double_audit": round(kappa, 4), "exclusions": excl})
    dev = read_json_ids(SLICES / "retail_dev_task_ids.json")
    excluded = {e["id"] for e in excl}
    write_json(SLICES / "retail_dev_clean_task_ids.json",
               {"slice": "retail_dev_clean", "benchmark": "tau2-bench-retail", "derived_from": "retail_dev_task_ids.json",
                "excluded": sorted(excluded), "task_ids": [t for t in dev if t not in excluded]})
    return {"rows": rows, "kappa": kappa, "exclusions": excl}


def read_json_ids(path) -> list[str]:
    import json
    data = json.loads(path.read_text())
    return data["task_ids"] if isinstance(data, dict) else data
