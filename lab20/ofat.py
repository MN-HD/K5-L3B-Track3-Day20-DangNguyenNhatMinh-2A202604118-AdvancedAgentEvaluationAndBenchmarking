"""Block 2 — Replicate & OFAT gap attribution.

Run 0 (Local) team harness / local sim / team model
Run 1         REF harness  / local sim / team model     Δ_Harness   = Run1 - Run0
Run 2         ref harness  / REF sim   / team model     Δ_Simulator = Run2 - Run1
Run 3 (Ref)   ref harness  / ref sim   / REF model      Δ_Model     = Run3 - Run2

All four runs MUST use the same task-id file, the same n_trials and finish without hitting the budget cap,
otherwise the attribution is not causal. Scores are computed on integer PASS COUNTS (final attempt of every
(task, trial)), so that Δs add up EXACTLY to the gap — never on rounded floats.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval_runner import run as run_eval  # noqa: E402

from .common import REPORTS, RUNS, SLICES, read_jsonl, write_csv  # noqa: E402

FACTORS = ("harness", "simulator", "model")
DELTA_NAMES = {"harness": "Δ_Harness", "simulator": "Δ_Simulator", "model": "Δ_Model"}
OFAT_COLUMNS = ["run", "harness", "simulator", "model", "changed_factor", "task_set_sha256", "trials", "passes",
                "pass_1", "delta_passes", "delta_pass_1", "attribution"]


def build_ofat_plan(local: dict | None = None, ref: dict | None = None) -> list[dict]:
    """Return the 4 run configs. Each item: {"run": str, "harness", "simulator", "model", "changed_factor"}.
    Run names: "Run 0 (Local)", "Run 1", "Run 2", "Run 3 (Ref)". ``changed_factor`` is None for Run 0, then the
    factor switched from local to ref, in FACTORS order."""
    local = local or {"harness": "team", "simulator": "local", "model": "team"}
    ref = ref or {"harness": "ref", "simulator": "ref", "model": "ref"}
    names = ("Run 0 (Local)", "Run 1", "Run 2", "Run 3 (Ref)")
    current = {factor: local[factor] for factor in FACTORS}
    plan = [dict(current, run=names[0], changed_factor=None)]
    for name, factor in zip(names[1:], FACTORS):
        current[factor] = ref[factor]
        plan.append(dict(current, run=name, changed_factor=factor))
    return plan


def validate_ofat_plan(plan: list[dict]) -> list[str]:
    """Return problems (empty == valid OFAT). A valid plan:
      * has len(FACTORS) + 1 runs and Run 0 has changed_factor None;
      * between run i-1 and run i EXACTLY one of FACTORS differs, and it equals plan[i]["changed_factor"];
      * every factor is changed exactly once (so the last run differs from Run 0 in every factor)."""
    if len(plan) != len(FACTORS) + 1:
        return [f"Expected {len(FACTORS) + 1} runs, got {len(plan)}."]
    if any(not set(FACTORS).union({"changed_factor"}).issubset(item) for item in plan):
        return ["Each run must specify all three factors and changed_factor."]

    problems = []
    if plan[0]["changed_factor"] is not None:
        problems.append("Run 0 must have no changed factor.")
    changes = []
    for index, (before, after) in enumerate(zip(plan, plan[1:]), 1):
        changed = [factor for factor in FACTORS if before[factor] != after[factor]]
        changes.extend(changed)
        if changed != [after["changed_factor"]]:
            problems.append(f"Run {index} changes {changed}; declared {after['changed_factor']!r}.")
    if sorted(changes) != sorted(FACTORS):
        problems.append("Each factor must change exactly once.")
    return problems


def final_attempts(records: list[dict]) -> dict[tuple[str, int], dict]:
    """{(task_id, trial): record of the LAST attempt (highest attempt index)} — earlier attempts are retries."""
    final = {}
    for record in records:
        key = (record["task_id"], record["trial"])
        if key not in final or record["attempt"] > final[key]["attempt"]:
            final[key] = record
    return final


def score(records: list[dict]) -> tuple[int, int]:
    """(passes, trials) over final attempts; a trial whose final attempt is 'error' counts as a failure."""
    fin = final_attempts(records)
    return sum(r["status"] == "pass" for r in fin.values()), len(fin)


def run_ofat(task_ids_file: Path, n_trials: int, budget_per_run: float, out_root: Path,
             plan: list[dict] | None = None) -> list[dict]:
    """Execute the plan with eval_runner.run (benchmark tau2-bench-retail) — one sub-directory per run named
    ``run{i}_h-<harness>_s-<sim>_m-<model>`` — and return
    [{**plan_item, "summary": summary_dict, "records": records}, ...].

    Raise ValueError if the plan is invalid, if any run stopped early (budget), or if the runs do not cover the
    IDENTICAL set of (task_id, trial) pairs (compare the sets from the logs, not only the summaries)."""
    plan = plan or build_ofat_plan()
    problems = validate_ofat_plan(plan)
    if problems:
        raise ValueError("Invalid OFAT plan: " + "; ".join(problems))

    from eval_runner.runner import load_task_ids

    expected_pairs = {(task, trial) for task in load_task_ids(task_ids_file)
                      for trial in range(n_trials)}
    results = []
    for index, item in enumerate(plan):
        config = {factor: item[factor] for factor in FACTORS}
        name = f"run{index}_h-{config['harness']}_s-{config['simulator']}_m-{config['model']}"
        out_dir = out_root / name
        summary = run_eval(
            "tau2-bench-retail", task_ids_file, n_trials, budget_per_run, out_dir,
            run_id=name, **config,
        )
        if summary["stopped_early"]:
            raise ValueError(f"{name} hit the budget cap.")
        records = read_jsonl(out_dir / "results.jsonl")
        pairs = set(final_attempts(records))
        if pairs != expected_pairs:
            missing = sorted(expected_pairs - pairs)[:5]
            extra = sorted(pairs - expected_pairs)[:5]
            raise ValueError(f"{name} does not cover the expected trials; missing={missing}, extra={extra}.")
        results.append(dict(item, summary=summary, records=records))
    return results


def attribution_table(results: list[dict], reference: dict) -> list[dict]:
    """Rows (keys = OFAT_COLUMNS) for the 4 runs, then 3 summary rows whose ``run`` is
    "Gap (Run 3 - Run 0)", "Reference (GV)" and "Replication residual (Ref - Run 3)".

    Per run: trials, passes, pass_1 = passes / trials (round 4); for Run i>0 delta_passes = passes_i - passes_{i-1},
    delta_pass_1 = delta_passes / trials (round 4) and attribution = DELTA_NAMES[changed_factor]; Run 0 leaves the
    delta columns empty. The Gap row carries delta_passes = passes_3 - passes_0 (+ delta_pass_1).
    The Reference row carries reference["passes"], reference["trials"], reference["pass_1"].
    The residual row carries delta_passes = reference passes - passes_3 (+ delta_pass_1).
    Raise AssertionError if sum(run deltas) != gap (integers!) or if the trials/task_set differ from the reference.
    """
    assert len(results) == len(FACTORS) + 1, "Expected all four OFAT runs."
    trials = reference["trials"]
    task_hash = reference["task_set_sha256"]
    assert trials > 0, "Reference must contain at least one trial."
    rows = []

    for item in results:
        passed, observed_trials = score(item["records"])
        assert observed_trials == trials, f"{item['run']} has a different trial count."
        assert item["summary"]["task_set_sha256"] == task_hash, f"{item['run']} has a different task set."
        row = dict.fromkeys(OFAT_COLUMNS, "")
        row.update({key: item[key] for key in ("run", *FACTORS, "changed_factor")})
        row.update(task_set_sha256=task_hash, trials=trials, passes=passed,
                   pass_1=round(passed / trials, 4))
        if rows:
            delta = passed - rows[-1]["passes"]
            row.update(delta_passes=delta, delta_pass_1=round(delta / trials, 4),
                       attribution=DELTA_NAMES[item["changed_factor"]])
        rows.append(row)

    gap = rows[-1]["passes"] - rows[0]["passes"]
    assert sum(row["delta_passes"] for row in rows[1:]) == gap, "Run deltas do not sum to the gap."
    residual = reference["passes"] - rows[-1]["passes"]
    for name, fields in (
        ("Gap (Run 3 - Run 0)", dict(delta_passes=gap, delta_pass_1=round(gap / trials, 4))),
        ("Reference (GV)", dict(trials=trials, passes=reference["passes"], pass_1=reference["pass_1"])),
        ("Replication residual (Ref - Run 3)",
         dict(delta_passes=residual, delta_pass_1=round(residual / trials, 4))),
    ):
        row = dict.fromkeys(OFAT_COLUMNS, "")
        row.update(run=name, task_set_sha256=task_hash, **fields)
        rows.append(row)
    return rows


def plot_waterfall(rows: list[dict], path: Path) -> None:
    """Waterfall: Run 0 total bar, one floating bar per Δ (blue = gain, red = loss), Run 3 total bar,
    dashed line at the reference score. Values are pass^1 in [0, 1]."""
    runs = [r for r in rows if r["run"].startswith("Run")]
    ref = next(r for r in rows if r["run"] == "Reference (GV)")
    ink, ink2, grid, gain, loss, total = "#191919", "#666666", "#e6e6e6", "#257de0", "#ec4647", "#8a8a8a"
    labels, bottoms, heights, colors, texts = [], [], [], [], []
    labels.append("Run 0\n(Local)")
    bottoms.append(0)
    heights.append(runs[0]["pass_1"])
    colors.append(total)
    texts.append(f"{runs[0]['pass_1']:.2f}")
    level = runs[0]["passes"]
    trials = runs[0]["trials"]
    for r in runs[1:]:
        d = r["delta_passes"]
        start = level / trials
        level += d
        labels.append(r["attribution"].replace("Δ_", "Δ "))
        bottoms.append(min(start, level / trials))
        heights.append(abs(d) / trials)
        colors.append(gain if d >= 0 else loss)
        texts.append(f"{d / trials:+.2f}")
    labels.append("Run 3\n(Ref)")
    bottoms.append(0)
    heights.append(runs[-1]["pass_1"])
    colors.append(total)
    texts.append(f"{runs[-1]['pass_1']:.2f}")

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    x = range(len(labels))
    ax.bar(x, heights, bottom=bottoms, color=colors, width=0.55, edgecolor="white", linewidth=2)
    for i, (b, h, t) in enumerate(zip(bottoms, heights, texts)):
        ax.text(i, b + h + 0.015, t, ha="center", va="bottom", fontsize=9, color=ink)
    lv = runs[0]["pass_1"]
    for i, r in enumerate(runs[1:], start=1):
        ax.plot([i - 1 + 0.275, i - 0.275], [lv, lv], color=ink2, linewidth=0.8)
        lv = r["pass_1"]
    ax.plot([len(runs) - 1 + 0.275, len(runs) - 0.275], [lv, lv], color=ink2, linewidth=0.8)
    ax.axhline(ref["pass_1"], color=ink2, linestyle="--", linewidth=1)
    ax.text(-0.4, ref["pass_1"] + 0.012, f"GV reference {ref['pass_1']:.2f}", ha="left", va="bottom",
            fontsize=8, color=ink2)
    ax.set_xticks(list(x), labels, fontsize=9, color=ink)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("pass^1 (same task ids, final attempts)", fontsize=9, color=ink2)
    ax.set_title("OFAT gap attribution — tau2-bench-lite retail", fontsize=11, color=ink, loc="left")
    ax.yaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    from matplotlib.patches import Patch
    handles = [Patch(color=total, label="absolute score"), Patch(color=gain, label="gain (Δ > 0)")]
    if any(r["delta_passes"] < 0 for r in runs[1:]):
        handles.append(Patch(color=loss, label="loss (Δ < 0)"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=len(handles))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def commentary(rows: list[dict]) -> str:
    """One technical paragraph (English or Vietnamese) that MUST state:
      * Run 0 and Run 3 pass^1 and the total gap in percentage points;
      * every Δ with its sign and its share of the gap (in %);
      * the LARGEST layer (by |Δ|) and that fixing it is priority #1;
      * the replication residual vs the GV reference.
    The grader checks that the largest layer's name (Harness / Simulator / Model) appears in the sentence that
    contains "priority #1"."""
    local, *changes, final = rows[:4]
    layers = [*changes, final]
    gap = rows[4]["delta_passes"]
    residual = rows[6]["delta_passes"]
    trials = local["trials"]
    parts = []
    for row in layers:
        delta = row["delta_passes"]
        layer = row["changed_factor"].capitalize()
        share = f"{delta / gap:+.1%} of the gap" if gap else "gap share undefined because the gap is zero"
        parts.append(f"{layer} {100 * delta / trials:+.1f} pp ({share})")
    largest = max(layers, key=lambda row: abs(row["delta_passes"]))
    priority = largest["changed_factor"].capitalize()
    return (
        f"Run 0 pass^1 was {local['pass_1']:.1%} and Run 3 was {final['pass_1']:.1%}, "
        f"a gap of {100 * gap / trials:+.1f} percentage points. "
        f"The one-factor changes were {', '.join(parts)}. "
        f"Fixing the {priority} layer is priority #1 because it had the largest absolute effect. "
        f"The replication residual (GV reference minus Run 3) was "
        f"{residual:+d} passes ({100 * residual / trials:+.1f} pp)."
    )


def run_block2(n_trials: int = 2, budget_per_run: float = 15.0) -> dict:
    task_file = SLICES / "retail_dev_task_ids.json"
    reference = json.loads((SLICES / "reference_score.json").read_text())
    results = run_ofat(task_file, n_trials, budget_per_run, RUNS / "ofat")
    rows = attribution_table(results, reference)
    write_csv(REPORTS / "ofat_attribution.csv", rows, OFAT_COLUMNS)
    plot_waterfall(rows, REPORTS / "waterfall_gap.png")
    text = commentary(rows)
    (REPORTS / "ofat_commentary.md").write_text(text + "\n", encoding="utf-8")
    return {"rows": rows, "commentary": text}
