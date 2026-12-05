"""Block 3.1 / 3.2 — reliability (pass^k + CI) and unit economics.

Definitions used for the frozen baseline (do not change them after C-M1):
  * trial  = (task_id, trial). Its outcome is the status of its FINAL attempt; 'error' counts as fail.
  * attempt = one line of results.jsonl. Retries are separate attempts and they COST money and time.
  * pass^k per task = C(c, k) / C(n, k)  (c = passed trials, n = trials of the task), averaged over tasks.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .ofat import final_attempts

Z95 = 1.959963984540054


def pass_hat_k(c: int, n: int, k: int) -> float:
    """Unbiased estimator of P(all k i.i.d. trials pass). Raise ValueError unless 0 <= c <= n and 1 <= k <= n."""
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError("Expected 0 <= c <= n and 1 <= k <= n.")
    return math.comb(c, k) / math.comb(n, k)


def per_task_counts(records: list[dict]) -> dict[str, tuple[int, int]]:
    """{task_id: (c, n)} computed on FINAL attempts."""
    counts = defaultdict(lambda: (0, 0))
    for (task_id, _), record in final_attempts(records).items():
        passed, trials = counts[task_id]
        counts[task_id] = (passed + (record["status"] == "pass"), trials + 1)
    return dict(counts)


def pass_k_values(counts: dict[str, tuple[int, int]], k: int) -> list[float]:
    """Per-task pass^k values, in sorted task_id order."""
    return [pass_hat_k(c, n, k) for _, (c, n) in sorted(counts.items())]


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 20261203, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the MEAN, resampling TASKS with replacement. Must be exactly:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, N, size=(n_boot, N))
        means = np.asarray(values)[idx].mean(axis=1)
        lo, hi = np.percentile(means, [100*alpha/2, 100*(1-alpha/2)])
    """
    n_tasks = len(values)
    if not n_tasks:
        raise ValueError("Bootstrap requires at least one task.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_tasks, size=(n_boot, n_tasks))
    means = np.asarray(values)[indices].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def wilson_ci(successes: int, total: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Wilson interval requires 0 <= successes <= total and total > 0.")
    p = successes / total
    scale = 1 + z ** 2 / total
    center = (p + z ** 2 / (2 * total)) / scale
    radius = z * math.sqrt(p * (1 - p) / total + z ** 2 / (4 * total ** 2)) / scale
    return max(0.0, center - radius), min(1.0, center + radius)


# --------------------------------------------------------------------------------------------- money
def alias_to_snapshot(registry: dict) -> dict[str, str]:
    """{alias: snapshot} for every target model and simulator in config/models.yaml."""
    return {e["alias"]: e["snapshot"] for sec in ("targets", "simulators") for e in registry[sec].values()}


def agent_cost_usd(rec: dict, registry: dict, pricing: dict) -> float:
    """Target-agent cost of ONE attempt. Logs carry the ALIAS -> resolve to the snapshot to find the price.
    ``agent_tokens.input`` INCLUDES ``cached_input`` (billed at the cached price)."""
    snapshot = alias_to_snapshot(registry)[rec["config"]["target_model"]]
    price = pricing["snapshots"][snapshot]
    tokens = rec["agent_tokens"]
    cached = tokens["cached_input"]
    return (
        (tokens["input"] - cached) * price["input"]
        + cached * price["cached_input"]
        + tokens["output"] * price["output"]
    ) / 1_000_000


def sim_cost_usd(rec: dict, registry: dict, pricing: dict) -> float:
    """User-simulator cost of ONE attempt (eval overhead, never cached)."""
    snapshot = alias_to_snapshot(registry)[rec["config"]["user_simulator"]]
    price = pricing["snapshots"][snapshot]
    tokens = rec["sim_tokens"]
    return (tokens["input"] * price["input"] + tokens["output"] * price["output"]) / 1_000_000


def unit_economics(records: list[dict], registry: dict, pricing: dict) -> dict:
    """Return a dict with (USD / seconds, NOT rounded):
      n_attempts, n_trials, n_solved                 (n_solved = trials whose final attempt passed)
      agent_cost_total_usd                           all attempts: pass + fail + error retries
      eval_overhead_usd                              simulator cost of all attempts (+ judge: none here)
      cost_per_solved_task_usd = agent_cost_total_usd / n_solved
      wall_clock_total_sec                           all attempts
      latency_per_solved_task_sec = wall_clock_total_sec / n_solved
      p50_latency_sec, p95_latency_sec               over SOLVED trials, where a trial's latency is the SUM of the
                                                     wall_clock_sec of all its attempts; np.percentile (linear)
      full_run_cost_usd = agent_cost_total_usd + eval_overhead_usd
    If n_solved == 0 the per-solved values are float('inf').
    """
    final = final_attempts(records)
    trial_latency = defaultdict(float)
    for record in records:
        key = (record["task_id"], record["trial"])
        trial_latency[key] += record["wall_clock_sec"]

    solved_latencies = [trial_latency[key] for key, record in final.items() if record["status"] == "pass"]
    solved = len(solved_latencies)
    agent_total = math.fsum(agent_cost_usd(rec, registry, pricing) for rec in records)
    simulator_total = math.fsum(sim_cost_usd(rec, registry, pricing) for rec in records)
    wall_total = math.fsum(trial_latency.values())
    p50, p95 = np.percentile(solved_latencies, [50, 95], method="linear") if solved else (math.inf, math.inf)
    return {
        "n_attempts": len(records),
        "n_trials": len(final),
        "n_solved": solved,
        "agent_cost_total_usd": agent_total,
        "eval_overhead_usd": simulator_total,
        "cost_per_solved_task_usd": agent_total / solved if solved else math.inf,
        "wall_clock_total_sec": wall_total,
        "latency_per_solved_task_sec": wall_total / solved if solved else math.inf,
        "p50_latency_sec": float(p50),
        "p95_latency_sec": float(p95),
        "full_run_cost_usd": agent_total + simulator_total,
    }


def reliability(records: list[dict], k: int) -> dict:
    """pass^1 (+ Wilson CI over all trials, + bootstrap CI), pass^k (+ bootstrap CI) and the pass^j curve
    for j = 1..min n. Requires every task to have n >= k trials (raise ValueError otherwise)."""
    counts = per_task_counts(records)
    if any(n < k for _, n in counts.values()):
        raise ValueError("some task has fewer than k trials — rerun before reporting pass^k")
    v1, vk = pass_k_values(counts, 1), pass_k_values(counts, k)
    succ, tot = sum(c for c, _ in counts.values()), sum(n for _, n in counts.values())
    n_min = min(n for _, n in counts.values())
    return {
        "N_tasks": len(counts), "n_trials": n_min, "k": k,
        "pass_1": float(np.mean(v1)), "pass_1_wilson_ci": list(wilson_ci(succ, tot)),
        "pass_1_bootstrap_ci": list(bootstrap_ci(v1)),
        "pass_k": float(np.mean(vk)), "pass_k_bootstrap_ci": list(bootstrap_ci(vk)),
        "pass_curve": {j: float(np.mean(pass_k_values(counts, j))) for j in range(1, n_min + 1)},
    }
