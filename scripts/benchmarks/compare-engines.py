#!/usr/bin/env python3
"""Compare two inference engines run on the same machine, model and test set (issue #210).

Reads the two horus-eval reports that scripts/eval/run-eval.py wrote with
--sample-resources (one with llama-server as `llm`, one with Sprout), measures
the two images with Docker, and prints the table the maintainers asked for:
container weight, inference time and efficiency, with answer quality beside
them so a faster engine that answers worse does not look better.

    python scripts/benchmarks/compare-engines.py \\
        --baseline benchmarks/eval-cpu16-wsl13g-standard-<date>.json \\
        --candidate benchmarks/eval-cpu16-wsl13g-sprout-<date>.json \\
        --out benchmarks/engines-cpu16-wsl13g-<date>

writes <out>.md and <out>.json. Never edit a measured number by hand: run again.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

GIB = 1024**3
DEFAULT_BASELINE_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-b11382"
DEFAULT_CANDIDATE_IMAGE = "horus-sprout:1.3.1"
LLM_CONTAINER = "llm"
HIGHER, LOWER = "higher", "lower"
# A lead smaller than this is reported as a tie: one run per engine.
TIE_SHARE = 0.05


def image_bytes(image: str) -> int | None:
    """Size of a local image as Docker stores it, or None when Docker or the image is missing."""
    if not shutil.which("docker"):
        return None
    result = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Size}}", image],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(result.stdout.strip()) if result.returncode == 0 else None
    except ValueError:
        return None


def _stat(summary: dict, key: str, field: str) -> float | None:
    value = summary.get(key)
    return value.get(field) if isinstance(value, dict) else None


def _rate(summary: dict, key: str) -> float | None:
    pct = _stat(summary, key, "pct")
    return pct / 100 if pct is not None else None


def measures(report: dict[str, Any]) -> dict[str, float | None]:
    """The figures of one horus-eval report that the comparison uses."""
    summary = report.get("summary") or {}
    llm = summary.get("llm") or {}
    resources = report.get("resources") or {}
    llm_peak = (resources.get("container_peak_mem_bytes") or {}).get(LLM_CONTAINER)
    generation_tps = llm.get("generation_tps")
    return {
        "questions": summary.get("questions"),
        "answer_correct_auto": _rate(summary, "answer_correct_auto"),
        "source_correct_auto": _rate(summary, "source_correct_auto"),
        "ttft_median_s": _stat(summary, "ttft_s", "median"),
        "total_median_s": _stat(summary, "total_s", "median"),
        "total_p90_s": _stat(summary, "total_s", "p90"),
        "prompt_tps": llm.get("prompt_tps"),
        "generation_tps": generation_tps,
        "llm_peak_gib": llm_peak / GIB if llm_peak else None,
        "stack_peak_gib": (resources.get("stack_peak_mem_bytes") or 0) / GIB or None,
        "generation_tps_per_gib": (
            generation_tps / (llm_peak / GIB) if generation_tps and llm_peak else None
        ),
    }


ROWS = (
    # key, label, unit, better, group
    ("image_gib", "Image on disk", "GiB", LOWER, "Container weight"),
    ("llm_peak_gib", "Peak memory of the llm container", "GiB", LOWER, "Container weight"),
    ("stack_peak_gib", "Peak memory of the whole stack", "GiB", LOWER, "Container weight"),
    ("ttft_median_s", "Time to first token, median", "s", LOWER, "Inference time"),
    ("total_median_s", "Time per answer, median", "s", LOWER, "Inference time"),
    ("total_p90_s", "Time per answer, p90", "s", LOWER, "Inference time"),
    ("prompt_tps", "Prompt reading", "tokens/s", HIGHER, "Inference time"),
    ("generation_tps", "Generation", "tokens/s", HIGHER, "Inference time"),
    (
        "generation_tps_per_gib",
        "Generation per GiB of llm memory",
        "tokens/s/GiB",
        HIGHER,
        "Efficiency",
    ),
    ("answer_correct_auto", "Answers correct (automatic)", "rate", HIGHER, "Quality"),
    ("source_correct_auto", "Sources correct (automatic)", "rate", HIGHER, "Quality"),
)


def verdict(base: float | None, cand: float | None, better: str) -> tuple[float | None, str]:
    """The candidate's lead over the baseline (positive = candidate better) and a word for it."""
    if base is None or cand is None or base == 0 or cand == 0:
        return None, "not measured"
    lead = cand / base - 1 if better == HIGHER else base / cand - 1
    if abs(lead) < TIE_SHARE:
        return lead, "tie"
    return lead, "candidate" if lead > 0 else "baseline"


def compare(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    baseline_image_bytes: int | None,
    candidate_image_bytes: int | None,
) -> list[dict[str, Any]]:
    base, cand = measures(baseline), measures(candidate)
    base["image_gib"] = baseline_image_bytes / GIB if baseline_image_bytes else None
    cand["image_gib"] = candidate_image_bytes / GIB if candidate_image_bytes else None
    rows = []
    for key, label, unit, better, group in ROWS:
        lead, who = verdict(base[key], cand[key], better)
        rows.append(
            {
                "group": group,
                "measure": label,
                "unit": unit,
                "better_is": better,
                "baseline": base[key],
                "candidate": cand[key],
                "candidate_lead": None if lead is None else round(lead, 4),
                "result": who,
            }
        )
    return rows


def _number(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value:.3f}" if abs(value) < 10 else f"{value:.1f}"


def markdown(rows: list[dict[str, Any]], names: tuple[str, str], notes: list[str]) -> str:
    base, cand = names
    lines = [
        f"| Group | Measure | {base} | {cand} | Unit | Better is | {cand}'s lead | Result |",
        "| --- | --- | ---: | ---: | --- | --- | ---: | --- |",
    ]
    for row in rows:
        lead = "–" if row["candidate_lead"] is None else f"{row['candidate_lead']:+.0%}"
        result = {"candidate": cand, "baseline": base}.get(row["result"], row["result"])
        lines.append(
            f"| {row['group']} | {row['measure']} | {_number(row['baseline'])} | "
            f"{_number(row['candidate'])} | {row['unit']} | {row['better_is']} | {lead} | {result} |"
        )
    lines += ["", *[f"- {note}" for note in notes]]
    return "\n".join(lines) + "\n"


def checks(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
    """What makes the two runs comparable, said in the report rather than assumed."""
    notes = [
        f"A lead under {TIE_SHARE:.0%} is a tie: one run per engine.",
        "Energy is not measured.",
    ]
    for key in ("testset",):
        if (baseline.get(key) or {}).get("sha256") != (candidate.get(key) or {}).get("sha256"):
            notes.append("WARNING: the two runs used different test sets.")
    machines = [(r.get("machine") or {}).get("cpu_model") for r in (baseline, candidate)]
    if machines[0] != machines[1]:
        notes.append(f"WARNING: different machines: {machines[0]!r} and {machines[1]!r}.")
    for name, report in (("baseline", baseline), ("candidate", candidate)):
        if not (report.get("run") or {}).get("completed"):
            notes.append(f"WARNING: the {name} run did not complete.")
        if not report.get("resources"):
            notes.append(f"WARNING: the {name} run has no resource samples (--sample-resources).")
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", required=True, type=Path, help="eval report, llama-server")
    parser.add_argument("--candidate", required=True, type=Path, help="eval report, Sprout")
    parser.add_argument("--baseline-name", default="llama-server")
    parser.add_argument("--candidate-name", default="Sprout")
    parser.add_argument("--baseline-image", default=DEFAULT_BASELINE_IMAGE)
    parser.add_argument("--candidate-image", default=DEFAULT_CANDIDATE_IMAGE)
    parser.add_argument("--out", type=Path, help="write <out>.md and <out>.json")
    args = parser.parse_args(argv)

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    images = image_bytes(args.baseline_image), image_bytes(args.candidate_image)
    rows = compare(baseline, candidate, *images)
    notes = checks(baseline, candidate)
    if None in images:
        notes.append("Image sizes need Docker with both images present: run where they were used.")
    text = markdown(rows, (args.baseline_name, args.candidate_name), notes)
    print(text, end="")
    if args.out:
        args.out.with_suffix(".md").write_text(text, encoding="utf-8")
        document = {
            "kind": "horus-engine-comparison",
            "schema_version": 1,
            "baseline": {
                "name": args.baseline_name,
                "report": str(args.baseline),
                "image": args.baseline_image,
            },
            "candidate": {
                "name": args.candidate_name,
                "report": str(args.candidate),
                "image": args.candidate_image,
            },
            "rows": rows,
            "notes": notes,
        }
        args.out.with_suffix(".json").write_text(
            json.dumps(document, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
