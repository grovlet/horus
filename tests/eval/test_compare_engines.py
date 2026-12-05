"""scripts/benchmarks/compare-engines.py: llama-server vs another engine (issue #210)."""

import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts" / "benchmarks" / "compare-engines.py"
GIB = 1024**3


@pytest.fixture(scope="module")
def engines():
    spec = importlib.util.spec_from_file_location("compare_engines", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def report(*, total, ttft, gen_tps, prompt_tps, llm_peak_gib, stack_gib, answers, sources):
    return {
        "run": {"completed": True},
        "testset": {"sha256": "a" * 64},
        "machine": {"cpu_model": "AMD Ryzen 7 5700U"},
        "summary": {
            "questions": 100,
            "answer_correct_auto": {"n": 100, "correct": answers, "pct": float(answers)},
            "source_correct_auto": {
                "n": 84,
                "correct": sources,
                "pct": round(100 * sources / 84, 1),
            },
            "total_s": {"n": 100, "median": total, "p90": total * 2},
            "ttft_s": {"n": 100, "median": ttft, "p90": ttft * 2},
            "llm": {"generation_tps": gen_tps, "prompt_tps": prompt_tps},
        },
        "resources": {
            "container_peak_mem_bytes": {"llm": int(llm_peak_gib * GIB), "mas": GIB},
            "stack_peak_mem_bytes": int(stack_gib * GIB),
        },
    }


LLAMA = report(
    total=18.0,
    ttft=6.0,
    gen_tps=10.0,
    prompt_tps=100.0,
    llm_peak_gib=4.0,
    stack_gib=10.0,
    answers=93,
    sources=80,
)
FAST = report(
    total=12.0,
    ttft=4.0,
    gen_tps=10.2,
    prompt_tps=150.0,
    llm_peak_gib=3.0,
    stack_gib=9.0,
    answers=93,
    sources=80,
)


def rows_by_measure(rows):
    return {row["measure"]: row for row in rows}


def test_each_measure_says_who_leads_by_how_much(engines):
    rows = rows_by_measure(engines.compare(LLAMA, FAST, int(0.5 * GIB), int(0.1 * GIB)))

    assert rows["Time per answer, median"]["result"] == "candidate"
    assert rows["Time per answer, median"]["candidate_lead"] == pytest.approx(0.5)
    assert rows["Prompt reading"]["candidate_lead"] == pytest.approx(0.5)
    assert rows["Generation"]["result"] == "tie"
    assert rows["Image on disk"]["candidate_lead"] == pytest.approx(4.0)
    assert rows["Peak memory of the llm container"]["baseline"] == pytest.approx(4.0)
    assert rows["Generation per GiB of llm memory"]["candidate"] == pytest.approx(3.4)
    assert rows["Answers correct (automatic)"]["result"] == "tie"


def test_a_faster_engine_that_answers_worse_shows_it(engines):
    worse = json.loads(json.dumps(FAST))
    worse["summary"]["answer_correct_auto"]["pct"] = 70.0

    rows = rows_by_measure(engines.compare(LLAMA, worse, None, None))

    assert rows["Answers correct (automatic)"]["result"] == "baseline"
    assert rows["Time per answer, median"]["result"] == "candidate"


def test_missing_figures_are_not_measured_not_zero(engines):
    rows = rows_by_measure(engines.compare(LLAMA, FAST, None, None))

    assert rows["Image on disk"]["result"] == "not measured"
    assert rows["Image on disk"]["candidate"] is None


def test_the_report_warns_when_runs_are_not_comparable(engines):
    other = json.loads(json.dumps(FAST))
    other["testset"]["sha256"] = "b" * 64
    other["machine"]["cpu_model"] = "Intel i7"
    other["run"]["completed"] = False
    other["resources"] = None

    notes = engines.checks(LLAMA, other)

    assert "WARNING: the two runs used different test sets." in notes
    assert any("different machines" in note for note in notes)
    assert "WARNING: the candidate run did not complete." in notes
    assert any("no resource samples" in note for note in notes)


def test_main_writes_markdown_and_json(engines, tmp_path, monkeypatch):
    base, cand = tmp_path / "llama.json", tmp_path / "sprout.json"
    base.write_text(json.dumps(LLAMA))
    cand.write_text(json.dumps(FAST))
    monkeypatch.setattr(engines, "image_bytes", lambda image: GIB)

    assert (
        engines.main(
            ["--baseline", str(base), "--candidate", str(cand), "--out", str(tmp_path / "engines")]
        )
        == 0
    )

    text = (tmp_path / "engines.md").read_text()
    assert (
        "| Inference time | Time per answer, median | 18.0 | 12.0 | s | lower | +50% | Sprout |"
        in text
    )
    document = json.loads((tmp_path / "engines.json").read_text())
    assert document["kind"] == "horus-engine-comparison"
    assert len(document["rows"]) == 11
