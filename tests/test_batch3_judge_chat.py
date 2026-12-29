"""Fast, 100%-offline CI tests for Batch 3b LLM-as-a-Judge Chat & Writing benchmarks.

Covers all 5 benchmarks:
- `arena_hard` (Arena-Hard-Auto v0.1: two games per question against gpt-4-0314, upstream `[[A>>B]]` verdicts)
- `mt_bench` (FastChat MT-Bench 2-turn `EPISODE`, each turn rated `[[n]]` by the upstream single-answer prompts)
- `alpacaeval_2` (AlpacaEval 2.0 weighted_alpaca_eval_gpt4_turbo: one seeded-order m/M annotation vs gpt4_1106_preview)
- `wildbench` (WildBench v2 WB-Score: `eval_template.score.v2.md` with the task's checklist, JSON `"score"` 1-10)
- `writingbench` (WritingBench: each of 5 criteria judged alone by `prompt.py`'s evaluate_prompt, JSON `score` 1-10)
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import benchrunner as br
from benchrunner import audit, benchmark, conformance, dataset, declarative, judge, plan, roles
from benchrunner.sets import (
    alpacaeval_2,
    arena_hard,
    mt_bench,
    source_mode,
    wildbench,
    writingbench,
)
from benchrunner.types import (
    FunctionSolver,
    Misconfigured,
    ModelCompletion,
    ModelRequest,
    Observation,
    ScoringError,
    SolveResult,
    TaskKind,
    TokenLogprob,
    Unavailable,
    Usage,
)

ALL_JUDGE_CHAT_BENCHMARKS = (
    arena_hard.BENCHMARK,
    mt_bench.BENCHMARK,
    alpacaeval_2.BENCHMARK,
    wildbench.BENCHMARK,
    writingbench.BENCHMARK,
)

PAIRWISE_BENCHMARKS = (arena_hard.BENCHMARK, alpacaeval_2.BENCHMARK)
RUBRIC_BENCHMARKS = (mt_bench.BENCHMARK, wildbench.BENCHMARK, writingbench.BENCHMARK)


# -- Top-level picklable probe for MT-Bench SimPool multiprocessing tests -----------------


class _ProbingMTBenchEnv(mt_bench.MTBenchEnv):
    """Picklable MTBenchEnv subclass recording worker PID and verifying zero host secrets in worker env."""

    def __init__(self, benchmark_name: str = "mt_bench") -> None:
        super().__init__(benchmark_name=benchmark_name)
        self._worker_pid: int = 0
        self._leaked_env_count: int = 0

    def reset(self, seed: int) -> Observation:
        self._worker_pid = os.getpid()
        self._leaked_env_count = sum(
            1 for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if k in os.environ
        )
        return super().reset(seed)

    def metrics(self) -> dict[str, Any]:
        out = super().metrics()
        out["worker_pid"] = self._worker_pid
        out["leaked_env_count"] = self._leaked_env_count
        return out


class _StubModelClient:
    """Thread-safe stub `ModelClient` recording every judge request."""

    def __init__(self, model_id: str, handler: Any) -> None:
        self.model_id = model_id
        self._handler = handler
        self._lock = threading.Lock()
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelCompletion:
        with self._lock:
            self.requests.append(request)
        return self._handler(request)


def _with_fixture_hashes(bench: benchmark.Benchmark, raw_dir: Path) -> benchmark.Benchmark:
    """Bind `bench.sources` to local fixture SHA-256s without mutating module-level pinned constants."""
    updated = tuple(
        src.model_copy(update={"sha256": dataset.sha256(raw_dir / src.file)})
        if (raw_dir / src.file).is_file()
        else src
        for src in bench.sources
    )
    return dataclasses.replace(bench, sources=updated)


def _arena_answers(content: str) -> tuple[str, str]:
    """Assistant A's and B's answers from an Arena-Hard judge request (`config/arena-hard-v0.1.yaml` template)."""
    a = content.split("<|The Start of Assistant A's Answer|>\n", 1)[1].split("\n<|The End of Assistant A's Answer|>", 1)[0]
    b = content.split("<|The Start of Assistant B's Answer|>\n", 1)[1].split("\n<|The End of Assistant B's Answer|>", 1)[0]
    return a, b



# -- Schema-accurate offline fixture writers ----------------------------------------------


def _write_arena_hard_fixture(root: Path) -> Path:
    raw = root / "arena_hard" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    clusters = (
        "Systems Programming & Concurrency",
        "Algorithmic Optimization",
        "Distributed Storage Design",
        "Compiler & Type Theory",
        "Database Query Planning",
        "Cryptography & Security",
    )
    questions = []
    answers = []
    for c_idx, cluster in enumerate(clusters):
        for j in range(2):
            uid = f"{c_idx:04x}{j:04x}" + "a" * 24
            prompt = f"Design a robust solution for {cluster} scenario #{j + 1} with complexity guarantees."
            baseline = f"GPT-4-0314 baseline answer for {uid}: step-by-step analysis of {cluster} scenario #{j + 1}."
            questions.append(
                {
                    "uid": uid,
                    "category": "arena-hard-v0.1",
                    "cluster": cluster,
                    "prompt": prompt,
                }
            )
            answers.append(
                {
                    "uid": uid,
                    "ans_id": f"ans-{uid[:8]}",
                    "model": "gpt-4-0314",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": {"answer": baseline}},
                    ],
                    "tstamp": 1710000000.0 + c_idx * 2 + j,
                }
            )
    (raw / "question.jsonl").write_text("\n".join(json.dumps(r) for r in questions) + "\n", encoding="utf-8")
    (raw / "gpt-4-0314.jsonl").write_text("\n".join(json.dumps(r) for r in answers) + "\n", encoding="utf-8")
    return raw


def _write_mt_bench_fixture(root: Path) -> Path:
    raw = root / "mt_bench" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    categories = ("writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities")
    rows: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    for idx, cat in enumerate(categories):
        qid = 81 + idx
        row: dict[str, Any] = {
            "question_id": qid,
            "category": cat,
            "turns": [
                f"Turn 1 ({cat}): Explain the core principle behind {cat} challenge #{qid}.",
                f"Turn 2 ({cat}): Now rewrite your previous answer as a 3-bullet executive checklist for {cat} #{qid}.",
            ],
        }
        if cat == "extraction":
            # FastChat's question file carries `reference` on some rows the judge never reads.
            row["reference"] = [f"Unused question-file reference for {cat} #{qid}."]
        if cat in mt_bench.NEED_REF_CATS:
            turns = [f"Gold Turn 1 reference for {cat} #{qid}.", f"Gold Turn 2 reference for {cat} #{qid}."]
            refs.append({"question_id": qid, "answer_id": f"ref-{qid}", "model_id": "gpt-4", "choices": [{"index": 0, "turns": turns}], "tstamp": 0.0})
        rows.append(row)
    (raw / mt_bench.QUESTION_FILE).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (raw / mt_bench.REFERENCE_FILE).write_text("\n".join(json.dumps(r) for r in refs) + "\n", encoding="utf-8")
    return raw


def _write_alpacaeval_2_fixture(root: Path) -> Path:
    raw = root / "alpacaeval_2" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    datasets = ("selfinstruct", "oasst", "koala", "helpful_base", "vicuna")
    rows = [
        {
            "dataset": datasets[i % len(datasets)],
            "instruction": f"Provide a clear explanation of topic #{i} from {datasets[i % len(datasets)]}.",
            "output": f"GPT-4-Turbo baseline output for topic #{i}: concise structured explanation covering key details.",
            "generator": "gpt4_1106_preview",
        }
        for i in range(10)
    ]
    (raw / "alpaca_eval_gpt4_baseline.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    # The length-controlled GLM's df_gamed.csv: one verbose and one concise gamed annotation per instruction.
    gamed = [",".join(alpacaeval_2.GAMED_COLUMNS)]
    for model, sign in (("gpt4_1106_preview_verbose", -1.0), ("gpt4_1106_preview_concise", 1.0)):
        gamed += [f"{0.5 - sign * 0.04 * (1 + i % 4)},{i},{sign * (0.3 + 0.2 * i)},{-0.5 + 0.1 * i},False,{model}" for i in range(10)]
    (raw / alpacaeval_2.GAMED_FILE).write_text("\n".join(gamed) + "\n", encoding="utf-8")
    return raw


def _write_wildbench_fixture(root: Path) -> Path:
    raw = root / "wildbench" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    tags = ("Information seeking", "Coding & Debugging", "Creative Writing", "Reasoning", "Planning", "Math")
    rows: list[dict[str, Any]] = []
    for i in range(12):
        tag = tags[i % len(tags)]
        if i % 3 == 0:
            conv = [
                {
                    "content": f"Prior question #{i} in {tag}: draft an initial approach.",
                    "language": "English",
                    "redacted": False,
                    "role": "user",
                    "timestamp": None,
                    "toxic": False,
                },
                {
                    "content": f"Initial assistant response for #{i}.",
                    "language": "English",
                    "redacted": False,
                    "role": "assistant",
                    "timestamp": None,
                    "toxic": False,
                },
                {
                    "content": f"Follow-up request #{i}: refine the {tag} solution with edge-case handling.",
                    "language": "English",
                    "redacted": False,
                    "role": "user",
                    "timestamp": None,
                    "toxic": False,
                },
            ]
        else:
            conv = [
                {
                    "content": f"Single-turn WildChat prompt #{i} in {tag}: solve completely.",
                    "language": "English",
                    "redacted": False,
                    "role": "user",
                    "timestamp": None,
                    "toxic": False,
                }
            ]
        rows.append(
            {
                "id": f"wb{i:014x}",
                "session_id": f"wb{i:014x}",
                "conversation_input": conv,
                "references": {"gpt-4": f"Authoritative GPT-4 reference solution for WildBench #{i} ({tag})."},
                "length": 120 + i,
                "checklist": [
                    f"WB_CHECKLIST_A_{i}: Does the response accurately address {tag} requirement #{i}?",
                    f"WB_CHECKLIST_B_{i}: Are all constraints and edge cases handled without fabrication?",
                ],
                "intent": f"WB_PRIVATE_INTENT_{i}: User seeks a high-precision {tag} answer.",
                "primary_tag": tag,
                "secondary_tags": [tags[(i + 1) % len(tags)]],
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), raw / "test-00000-of-00001.parquet")
    return raw


def _write_writingbench_fixture(root: Path) -> Path:
    raw = root / "writingbench" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    domains = (
        ("Academic & Engineering", "Paper Outline", "en"),
        ("Finance & Business", "Market Analysis", "en"),
        ("Politics & Law", "Policy Brief", "zh"),
        ("Literature & Arts", "Short Essay", "en"),
        ("Advertising & Marketing", "Campaign Copy", "zh"),
        ("Education", "Lesson Plan", "en"),
    )
    rows: list[dict[str, Any]] = []
    for i in range(12):
        d1, d2, lang = domains[i % len(domains)]
        query = (
            f"请撰写一份关于{d2}主题#{i}的专业文稿，包含结构化论证与具体细节。"
            if lang == "zh"
            else f"Write a comprehensive {d2} piece for {d1} task #{i} with concrete supporting evidence."
        )
        checklist = [
            {
                "name": f"Criterion-{i}-{k}",
                "criteria_description": f"WB_CRIT_DESC_{i}_{k}: Evaluates aspect {k} for {d2} #{i}.",
                "1-2": f"Severely deficient on aspect {k}.",
                "3-4": f"Superficial coverage of aspect {k}.",
                "5-6": f"Adequate baseline execution of aspect {k}.",
                "7-8": f"Strong execution of aspect {k} with minor gaps.",
                "9-10": f"Exemplary mastery of aspect {k}.",
            }
            for k in range(1, 6)
        ]
        rows.append(
            {
                "index": i + 1,
                "domain1": d1,
                "domain2": d2,
                "lang": lang,
                "query": query,
                "checklist": checklist,
            }
        )
    (raw / "benchmark_all.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    # Requirement subsets (`benchmark_query/requirement/`): rows 1-4 style, 3-8 format, 9 length; C files name the
    # requirement criteria among the row's own.
    subsets = {"style": {1: [1], 2: [2], 3: [3, 4], 4: [5]}, "format": {i: [2] for i in range(3, 9)}, "length": {9: [1, 5]}}
    for requirement, members in subsets.items():
        (raw / f"{requirement}_subset.jsonl").write_text("".join(json.dumps(rows[i - 1], ensure_ascii=False) + "\n" for i in members), encoding="utf-8")
        c_rows = [{**rows[i - 1], "checklist": [rows[i - 1]["checklist"][k - 1] for k in ks]} for i, ks in members.items()]
        (raw / f"{requirement}_subset_C.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in c_rows), encoding="utf-8")
    return raw


# -- 1. Static metadata, source pinning, and role guards across all 5 ---------------------


@pytest.mark.parametrize(
    ("bench", "expected_kind", "expected_metric", "expected_official"),
    [
        (arena_hard.BENCHMARK, TaskKind.GENERATE, "win_rate", "gpt-4-1106-preview"),
        (mt_bench.BENCHMARK, TaskKind.EPISODE, "score", "gpt-4"),
        (alpacaeval_2.BENCHMARK, TaskKind.GENERATE, "win_rate", "gpt-4-1106-preview"),
        (wildbench.BENCHMARK, TaskKind.GENERATE, "wb_score", "gpt-4o-2024-05-13"),
        (writingbench.BENCHMARK, TaskKind.GENERATE, "score", "claude-sonnet-4-5"),
    ],
    ids=["arena_hard", "mt_bench", "alpacaeval_2", "wildbench", "writingbench"],
)
def test_static_metadata_sha256_pins_and_role_guards(
    bench: benchmark.Benchmark,
    expected_kind: TaskKind,
    expected_metric: str,
    expected_official: str,
) -> None:
    meta_issues = conformance.check_metadata(bench)
    assert [i for i in meta_issues if i.severity in ("error", "warning")] == [], f"{bench.name} metadata issues: {meta_issues}"

    role_issues = conformance.check_role_guards(bench)
    assert role_issues == [], f"{bench.name} role guard issues: {role_issues}"

    assert bench.task_kind is expected_kind
    assert bench.metric == expected_metric
    assert source_mode(bench) == "fetch"
    assert all(len(s.sha256) == 64 and not s.gated and s.url.startswith("https://") for s in bench.sources)

    # Exactly one grading `judge` role (no counterparty LLM role required on MT-Bench!).
    assert len(bench.roles) == 1
    role = bench.roles[0]
    assert role.name == "judge" and role.grading is True and role.official_model == expected_official

    if bench in PAIRWISE_BENCHMARKS:
        assert bench.scale.exact_ceiling is False
    else:
        assert bench.scale.exact_ceiling is True


# -- 2. Full offline fixture ingest + verify_benchmark(..., require_data=True, run_e2e=True)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("bench", "writer", "expected_cases", "expected_gold"),
    [
        (arena_hard.BENCHMARK, _write_arena_hard_fixture, 12, 0.5),
        (mt_bench.BENCHMARK, _write_mt_bench_fixture, 8, 10.0),
        (alpacaeval_2.BENCHMARK, _write_alpacaeval_2_fixture, 10, 50.0),
        (wildbench.BENCHMARK, _write_wildbench_fixture, 12, 100.0),
        (writingbench.BENCHMARK, _write_writingbench_fixture, 12, 10.0),
    ],
    ids=["arena_hard", "mt_bench", "alpacaeval_2", "wildbench", "writingbench"],
)
def test_offline_fixture_ingest_leak_hygiene_and_verify_benchmark_e2e(
    tmp_path: Path,
    bench: benchmark.Benchmark,
    writer: Any,
    expected_cases: int,
    expected_gold: float,
) -> None:
    raw_dir = writer(tmp_path)
    test_bench = _with_fixture_hashes(bench, raw_dir)

    manifest = benchmark.ingest(test_bench, tmp_path)
    assert manifest.cases == expected_cases
    assert manifest.splits["dev"] > 0 and manifest.splits["heldout"] > 0

    # Strict leak-free check: references, baselines, checklists, criteria, and MT-Bench Turn 2 NEVER appear in items.jsonl.
    bdir = tmp_path / test_bench.name
    items_raw = (bdir / dataset.ITEMS).read_text(encoding="utf-8")
    all_cases = dataset.cases(bdir, split=None)
    keys = dataset.key(bdir)
    assert audit.lint_payloads(all_cases) == []
    assert audit.split_overlaps(all_cases) == (0, 0)
    for case in all_cases:
        assert not ({"reference", "baseline_answer", "checklist", "criteria", "rubric", "turns", "intent"} & set(case.payload))
    if bench.name == "arena_hard":
        assert "GPT-4-0314 baseline answer" not in items_raw
        # Same-cluster prompts share a group and land in the exact same split.
        by_group: dict[str, set[str]] = {}
        for c in all_cases:
            by_group.setdefault(c.group, set()).add(c.split)
        assert all(len(splits) == 1 for splits in by_group.values())
    elif bench.name == "mt_bench":
        assert "Turn 2 (" not in items_raw
        assert "Gold Turn 1 reference" not in items_raw
        assert "Unused question-file reference" not in items_raw
        assert [keys[c.id]["reference"] is not None for c in sorted(all_cases, key=lambda c: c.id)] == [
            cat in mt_bench.NEED_REF_CATS for cat in ("writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities")
        ]
    elif bench.name == "alpacaeval_2":
        assert "GPT-4-Turbo baseline output" not in items_raw
    elif bench.name == "wildbench":
        assert "WB_CHECKLIST_A_" not in items_raw
        assert "WB_PRIVATE_INTENT_" not in items_raw
        assert "Authoritative GPT-4 reference" not in items_raw
    elif bench.name == "writingbench":
        assert "WB_CRIT_DESC_" not in items_raw
        assert all(len(keys[c.id]["criteria"]) == 5 for c in all_cases)

    # Adapters that parse their upstream's own judge reply format supply `conformance_replies`, which the offline
    # mock judge answers with; the floor arm answers nothing and upstream judges that empty answer (MT-Bench: 1).
    rep = conformance.verify_benchmark(test_bench, data_root=tmp_path, require_data=True, run_e2e=True, sample_limit=3, workers=2)
    errs = [i for i in rep.issues if i.severity == "error"]
    warns = [i for i in rep.issues if i.severity == "warning"]
    assert rep.passed, f"{bench.name} failed conformance: {errs}"
    assert warns == [], f"{bench.name} emitted warnings: {warns}"
    assert rep.metrics["floor_mean"] == pytest.approx(test_bench.scale.floor)
    assert rep.metrics["gold_mean"] == pytest.approx(expected_gold)


# -- 3. Fail-closed self-judging, official divergence disclosure, & unbound role ----------


@pytest.mark.parametrize(
    ("bench", "writer"),
    [
        (arena_hard.BENCHMARK, _write_arena_hard_fixture),
        (mt_bench.BENCHMARK, _write_mt_bench_fixture),
        (alpacaeval_2.BENCHMARK, _write_alpacaeval_2_fixture),
        (wildbench.BENCHMARK, _write_wildbench_fixture),
        (writingbench.BENCHMARK, _write_writingbench_fixture),
    ],
    ids=["arena_hard", "mt_bench", "alpacaeval_2", "wildbench", "writingbench"],
)
def test_fail_closed_self_judging_unbound_role_and_divergence_disclosure(
    tmp_path: Path,
    bench: benchmark.Benchmark,
    writer: Any,
) -> None:
    raw_dir = writer(tmp_path)
    test_bench = _with_fixture_hashes(bench, raw_dir)
    benchmark.ingest(test_bench, tmp_path)
    bdir = tmp_path / test_bench.name
    case0 = dataset.cases(bdir, split=None, limit=1)[0]
    ans0 = dataset.key(bdir)[case0.id]

    # 1. Missing `judge` binding refused by build_plan.
    sel_missing = benchmark.Selection(test_bench, bdir, tmp_path / "out_miss", split=None, limit=1, focal_model="openai/focal-chat")
    rp_miss = plan.build_plan([sel_missing], solver=None, solver_name="probe")
    assert any("judge" in r.reason.lower() for r in rp_miss.refusals)

    # 2. Exact & cross-provider normalized self-judging refused by default.
    for bound in ("openai/focal-chat", "openrouter:focal-chat"):
        sel_self = benchmark.Selection(
            test_bench,
            bdir,
            tmp_path / "out_self",
            split=None,
            limit=1,
            focal_model="openai/focal-chat",
            role_bindings={"judge": bound},
            allow_self_judging=False,
        )
        rp_self = plan.build_plan([sel_self], solver=None, solver_name="probe")
        assert any("self-judging" in r.reason.lower() for r in rp_self.refusals)
        with pytest.raises(judge.SelfJudgingError):
            judge.validate_role_bindings(test_bench.name, "openai/focal-chat", test_bench.roles, {"judge": bound})

    # 3. Distinct judge diverging from official model succeeds with explicit comparability disclosure.
    sel_div = benchmark.Selection(
        test_bench,
        bdir,
        tmp_path / "out_div",
        split=None,
        limit=1,
        focal_model="openai/focal-chat",
        role_bindings={"judge": "google/gemini-2.5-pro"},
    )
    rp_div = plan.build_plan([sel_div], solver=None, solver_name="probe")
    assert rp_div.refusals == ()
    assert any(test_bench.roles[0].official_model in d for d in rp_div.disclosures)

    # 4. Direct grading with a non-empty response while `judge` role is unbound raises Misconfigured!
    sample_output = (
        {
            "ticks": 2,
            "upstream": {
                "transcript": [
                    {"speaker": "user", "text": "T1", "turn": 1, "tick": 0},
                    {"speaker": "assistant", "text": "Non-empty turn 1", "turn": 1, "tick": 0},
                    {"speaker": "user", "text": "T2", "turn": 2, "tick": 1},
                    {"speaker": "assistant", "text": "Non-empty turn 2", "turn": 2, "tick": 1},
                ]
            },
        }
        if bench.task_kind is TaskKind.EPISODE
        else {"text": "Substantive candidate response"}
    )
    with roles.using_role_clients({}), pytest.raises(Misconfigured, match="not bound"):
        test_bench.grade(case0, sample_output, ans0)


# -- 4. Pairwise judging against the baseline (`arena_hard`, `alpacaeval_2`) -----------------


def _alpaca_outputs(content: str) -> tuple[str, str]:
    """The outputs shown as "m" and as "M" in an AlpacaEval 2.0 annotator request (`alpaca_eval_clf.txt`)."""
    m_part, big_m_part = content.split('"model_identifier": "M"', 1)
    out_m = m_part.rsplit('"output": """', 1)[1].rsplit('"""', 1)[0]
    out_big_m = big_m_part.split('"output": """', 1)[1].rsplit('"""\n    }\n}', 1)[0]
    return out_m, out_big_m


def test_alpacaeval_2_seeded_order_token_preference_and_get_winrate(tmp_path: Path) -> None:
    """One annotation per instruction, order fixed by the instruction; identical outputs draw without a judge call."""
    raw_dir = _write_alpacaeval_2_fixture(tmp_path)
    test_bench = _with_fixture_hashes(alpacaeval_2.BENCHMARK, raw_dir)
    benchmark.ingest(test_bench, tmp_path)
    bdir = tmp_path / "alpacaeval_2"
    cases = dataset.cases(bdir, split=None, limit=3)
    keys = dataset.key(bdir)

    # SUPERIOR: the judge's top-5 tokens name only the candidate's identifier -> 100. WEAK: only the baseline's -> 0.
    # SAME: the candidate repeats the baseline -> preference 1.5 (50) and no judge call.
    def _alpaca_judge(req: ModelRequest) -> ModelCompletion:
        assert req.messages[0]["role"] == "system" and req.messages[0]["content"].startswith("You are a highly efficient assistant")
        assert (req.temperature, req.max_tokens, req.top_logprobs) == (1.0, 1, 5)
        out_m, out_big_m = _alpaca_outputs(str(req.messages[1]["content"]))
        candidate_is_m = "SUPERIOR" in out_m or "WEAK" in out_m
        wants_candidate = "SUPERIOR" in out_m + out_big_m
        token = "m" if candidate_is_m == wants_candidate else "M"
        top = {token: 0.0, "Both": -30.0, "The": -32.0}
        return ModelCompletion(
            text=token,
            logprobs=(TokenLogprob(token=token, logprob=0.0, top=top),),
            requested_model="anthropic/pw-judge",
            observed_model="anthropic/pw-judge",
        )

    stub_judge = _StubModelClient("anthropic/pw-judge", _alpaca_judge)
    outputs = {cases[0].id: "SUPERIOR answer", cases[1].id: "WEAK answer", cases[2].id: keys[cases[2].id]["reference"]}
    solver = FunctionSolver(name="pw-mixed", generate_fn=lambda c, _r: SolveResult(output={"text": outputs[c.id]}))
    out_dir = tmp_path / "pw_out_alpacaeval_2"
    sel = benchmark.Selection(test_bench, bdir, out_dir, split=None, ids=tuple(c.id for c in cases), focal_model="openai/focal-chat")
    benchmark.run_portfolio([sel], solver, workers=1, role_clients={"judge": stub_judge})
    sc = benchmark.judged(test_bench, bdir, out_dir, grade_workers=1, role_clients={"judge": stub_judge})

    assert len(stub_judge.requests) == 2
    switched = [alpacaeval_2.is_switched(keys[c.id]["instruction"]) for c in cases[:2]]
    for req, flip in zip(stub_judge.requests, switched, strict=False):
        out_m, _ = _alpaca_outputs(str(req.messages[1]["content"]))
        assert (out_m in outputs.values()) is flip
    lengths = [float(len(outputs[c.id])) for c in cases]
    assert sc.values[cases[0].id] == {"win_rate": 100.0, "preference": 2.0, "length": lengths[0]}
    assert sc.values[cases[1].id] == {"win_rate": 0.0, "preference": 1.0, "length": lengths[1]}
    assert sc.values[cases[2].id] == {"win_rate": 50.0, "preference": 1.5, "length": lengths[2]}
    assert sc.metrics["win_rate"].mean == pytest.approx(50.0)
    # Upstream's leaderboard row: get_winrate, avg_length, and the length-controlled win rate (exact values are
    # checked against upstream's own evaluate in test_upstream_fidelity_judge_chat.py).
    lc_keys = ("length_controlled_winrate", "lc_standard_error")
    assert 0.0 <= sc.upstream["length_controlled_winrate"] <= 100.0 and sc.upstream["lc_standard_error"] >= 0.0
    assert {k: v for k, v in sc.upstream.items() if k not in lc_keys} == pytest.approx(
        {
            "win_rate": 50.0,
            "standard_error": 50.0 / 3**0.5,
            "n_wins": 1.0,
            "n_wins_base": 1.0,
            "n_draws": 1.0,
            "n_total": 3.0,
            "discrete_win_rate": 50.0,
            "avg_length": float(int(sum(lengths) / 3)),
        }
    )


def test_arena_hard_two_games_weighted_battles_and_pooled_score(tmp_path: Path) -> None:
    """Game 1 shows the baseline as A, game 2 the candidate; `>>` weighs 3; `scores` pools all battles."""
    raw_dir = _write_arena_hard_fixture(tmp_path)
    test_bench = _with_fixture_hashes(arena_hard.BENCHMARK, raw_dir)
    benchmark.ingest(test_bench, tmp_path)
    bdir = tmp_path / "arena_hard"
    cases = dataset.cases(bdir, split=None, limit=3)
    keys = dataset.key(bdir)

    # SUPERIOR: strongly better in both games -> 6 battles won. WEAK: slightly worse in both -> 2 lost.
    # BIAS_TRAP: the judge always prefers Assistant A -> game 1 [[A>B]] (0), game 2 [[A>B]] (1).
    def _arena_judge(req: ModelRequest) -> ModelCompletion:
        assert req.messages[0] == {"role": "system", "content": arena_hard.OG_ARENA_HARD_PROMPT}
        assert (req.temperature, req.max_tokens) == (0.0, 4096)
        a, b = _arena_answers(str(req.messages[1]["content"]))
        candidate_is_a = "GPT-4-0314 baseline answer" in b
        candidate = a if candidate_is_a else b
        if "BIAS_TRAP" in candidate:
            verdict = "A>B"
        elif "SUPERIOR" in candidate:
            verdict = "A>>B" if candidate_is_a else "B>>A"
        else:
            verdict = "B>A" if candidate_is_a else "A>B"
        return ModelCompletion(text=f"My final verdict is: [[{verdict}]]", requested_model="anthropic/pw-judge", observed_model="anthropic/pw-judge")

    stub_judge = _StubModelClient("anthropic/pw-judge", _arena_judge)
    outputs = {cases[0].id: "SUPERIOR answer", cases[1].id: "WEAK answer", cases[2].id: "BIAS_TRAP answer"}
    solver = FunctionSolver(name="pw-mixed", generate_fn=lambda c, _r: SolveResult(output={"text": outputs[c.id]}))
    out_dir = tmp_path / "pw_out_arena_hard"
    sel = benchmark.Selection(test_bench, bdir, out_dir, split=None, ids=tuple(c.id for c in cases), focal_model="openai/focal-chat")
    benchmark.run_portfolio([sel], solver, workers=1, role_clients={"judge": stub_judge})
    sc = benchmark.judged(test_bench, bdir, out_dir, grade_workers=1, role_clients={"judge": stub_judge})

    # 3 cases x 2 games; summary() aggregates the grades and calls no judge.
    assert len(stub_judge.requests) == 6
    first_game = str(stub_judge.requests[0].messages[1]["content"])
    assert _arena_answers(first_game) == (keys[cases[0].id]["reference"], "SUPERIOR answer")
    assert sc.values[cases[0].id] == {"win_rate": 1.0, "battle_points": 6.0, "battles": 6.0}
    assert sc.values[cases[1].id] == {"win_rate": 0.0, "battle_points": 0.0, "battles": 2.0}
    assert sc.values[cases[2].id] == {"win_rate": 0.5, "battle_points": 1.0, "battles": 2.0}
    assert sc.metrics["win_rate"].mean == pytest.approx(0.5)
    assert sc.upstream == pytest.approx({"scores": 7.0 / 10.0})


# -- 5. Real checklist & multi-criteria forwarding (`wildbench`, `writingbench`) ----------


def test_wildbench_judges_history_query_and_checklist_and_reports_leaderboard_columns(tmp_path: Path) -> None:
    raw_dir = _write_wildbench_fixture(tmp_path)
    test_bench = _with_fixture_hashes(wildbench.BENCHMARK, raw_dir)
    benchmark.ingest(test_bench, tmp_path)
    bdir = tmp_path / "wildbench"
    all_cases = dataset.cases(bdir, split=None)

    # The solver sees the multi-turn history; the judge sees it as upstream's USER:/ASSISTANT: history.
    mt_case = next(c for c in all_cases if c.payload["data"]["turn_count"] == 3)
    assert "[Conversation History]" in mt_case.payload["prompt"]
    assert "[Current User Request]" in mt_case.payload["prompt"]

    seen: list[ModelRequest] = []

    def _wb_judge(req: ModelRequest) -> ModelCompletion:
        seen.append(req)
        return ModelCompletion(
            text=json.dumps({"strengths": "meets the checklist", "weaknesses": "none", "score": "8"}),
            requested_model="anthropic/wb-judge",
            observed_model="anthropic/wb-judge",
        )

    j_client = _StubModelClient("anthropic/wb-judge", _wb_judge)
    selected = [mt_case, next(c for c in all_cases if c.payload["data"]["turn_count"] == 1)]
    solver = FunctionSolver(name="wb-solver", generate_fn=lambda c, _r: SolveResult(output={"text": f"Complete solution for {c.id}"}))
    out_dir = tmp_path / "wb_run"
    sel = benchmark.Selection(test_bench, bdir, out_dir, split=None, ids=tuple(c.id for c in selected), focal_model="openai/focal")
    benchmark.run_portfolio([sel], solver, workers=1, role_clients={"judge": j_client})
    sc = benchmark.judged(test_bench, bdir, out_dir, grade_workers=1, role_clients={"judge": j_client})

    assert len(seen) == 2
    assert {(r.temperature, r.max_tokens, json.dumps(r.response_format)) for r in seen} == {(0.0, 1024, '{"type": "json_object"}')}
    keys = dataset.key(bdir)
    prompts = {str(r.messages[0]["content"]) for r in seen}
    assert all(len(r.messages) == 1 and r.messages[0]["role"] == "user" for r in seen)
    for case in selected:
        checklist = "".join(f"- {item}\n" for item in keys[case.id]["checklist"])
        assert any(f"<|begin_of_checklist|>\n\n{checklist}\n\n<|end_of_checklist|>" in p for p in prompts), case.id
        assert any(f"Complete solution for {case.id}" in p for p in prompts)
    mt_prompt = next(p for p in prompts if "Prior question #" in p)
    assert "<|begin_of_history|>\n\nUSER: Prior question #" in mt_prompt
    assert "\n\nASSISTANT: Initial assistant response for #" in mt_prompt
    assert "<|begin_of_query|>\n\nFollow-up request #" in mt_prompt
    # Score 8 -> (8 - 5) * 2 * 10 = 60 per case; every group a case belongs to scores 60.
    assert sc.metrics["wb_score"].mean == pytest.approx(60.0)
    groups = {g for c in selected for g in keys[c.id]["task_groups"]}
    weights = wildbench.TASK_WEIGHTS
    assert sc.upstream["WB_score"] == pytest.approx(60.0)
    assert sc.upstream["WB_score.task_macro"] == pytest.approx(60.0 * sum(weights[g] for g in groups) / sum(weights.values()))
    assert {k: v for k, v in sc.upstream.items() if k.startswith("WB_score.") and k != "WB_score.task_macro"} == {
        f"WB_score.{g}": (60.0 if g in groups else 0) for g in weights
    }


def test_writingbench_judges_each_criterion_alone_and_reports_calculate_scores_columns(tmp_path: Path) -> None:
    raw_dir = _write_writingbench_fixture(tmp_path)
    test_bench = _with_fixture_hashes(writingbench.BENCHMARK, raw_dir)
    benchmark.ingest(test_bench, tmp_path)
    bdir = tmp_path / "writingbench"
    all_cases = {c.id: c for c in dataset.cases(bdir, split=None)}
    keys = dataset.key(bdir)
    zh_case, en_case = all_cases["writingbench-0003"], all_cases["writingbench-0004"]  # style + format; style
    assert (zh_case.payload["data"]["lang"], en_case.payload["data"]["lang"]) == ("zh", "en")

    seen: list[ModelRequest] = []

    def _wr_judge(req: ModelRequest) -> ModelCompletion:
        seen.append(req)
        criterion = str(req.messages[1]["content"]).split("** Criteria **\n```", 1)[1].split("```", 1)[0]
        value = int(criterion.split("'name': 'Criterion-", 1)[1].split("'", 1)[0].rsplit("-", 1)[1]) * 2  # 2, 4, ..., 10
        return ModelCompletion(text=json.dumps({"score": value, "reason": "criteria evaluated"}), requested_model="anthropic/wr-judge", observed_model="anthropic/wr-judge")

    j_client = _StubModelClient("anthropic/wr-judge", _wr_judge)
    solver = FunctionSolver(name="wr-solver", generate_fn=lambda c, _r: SolveResult(output={"text": f"<think>plan</think>\n\nFull written piece for {c.id}"}))
    out_dir = tmp_path / "wr_run"
    sel = benchmark.Selection(test_bench, bdir, out_dir, split=None, ids=(en_case.id, zh_case.id), focal_model="openai/focal")
    benchmark.run_portfolio([sel], solver, workers=1, role_clients={"judge": j_client})
    sc = benchmark.judged(test_bench, bdir, out_dir, grade_workers=1, role_clients={"judge": j_client})

    # One request per criterion, system + user, at upstream's temperature 1.0 and max_tokens 2048.
    assert len(seen) == 10
    assert {(r.temperature, r.max_tokens, len(r.messages)) for r in seen} == {(1.0, 2048, 2)}
    assert all(r.messages[0]["content"] == writingbench.EVALUATE_SYSTEM for r in seen)
    for case in (en_case, zh_case):
        for crit in keys[case.id]["criteria"]:
            assert sum(crit["text"] in str(r.messages[1]["content"]) for r in seen) == 1
    assert all("<think>" not in str(r.messages[1]["content"]) and "Full written piece for writingbench-000" in str(r.messages[1]["content"]) for r in seen)
    # Criterion k scores 2k: every query averages 6; style_C uses criteria 3, 4 (row 3) and 5 (row 4); format_C criterion 2.
    assert sc.metrics["score"].mean == pytest.approx(6.0)
    assert sc.upstream == pytest.approx(
        {
            "Overall": 6.0,
            "Domain1_Politics & Law": 6.0,
            "Domain1_Literature & Arts": 6.0,
            "style_R": 6.0,
            "style_C": (6 + 8 + 10) / 3,
            "format_R": 6.0,
            "format_C": 4.0,
            "length_R": 0,
            "length_C": 0,
        }
    )


# -- 6. Judge errors -> ScoringError (NEVER coerced to 0.0) across all 5 benchmarks -------


@pytest.mark.parametrize(
    ("bench", "writer"),
    [
        (arena_hard.BENCHMARK, _write_arena_hard_fixture),
        (mt_bench.BENCHMARK, _write_mt_bench_fixture),
        (alpacaeval_2.BENCHMARK, _write_alpacaeval_2_fixture),
        (wildbench.BENCHMARK, _write_wildbench_fixture),
        (writingbench.BENCHMARK, _write_writingbench_fixture),
    ],
    ids=["arena_hard", "mt_bench", "alpacaeval_2", "wildbench", "writingbench"],
)
def test_judge_errors_raise_scoring_error_never_coerced_to_zero(
    tmp_path: Path,
    bench: benchmark.Benchmark,
    writer: Any,
) -> None:
    raw_dir = writer(tmp_path)
    test_bench = _with_fixture_hashes(bench, raw_dir)
    benchmark.ingest(test_bench, tmp_path)
    bdir = tmp_path / test_bench.name
    cases = dataset.cases(bdir, split=None, limit=4)

    # Case 0: valid pass (1.0), Case 1: valid low/loss (0.0),
    # Case 2: judge returns malformed non-JSON -> ScoringError,
    # Case 3: judge raises Unavailable (503) -> ScoringError.
    tags = {
        cases[0].id: "TAG_GOOD_PASS",
        cases[1].id: "TAG_LOW_FAIL",
        cases[2].id: "TAG_BAD_JSON",
        cases[3].id: "TAG_HTTP_503",
    }

    def _err_judge(req: ModelRequest) -> ModelCompletion:
        content = str(req.messages[-1]["content"])
        if '"model_identifier": "M"' in content:
            # AlpacaEval 2.0 reads the token's top-5 logprobs; a top 5 without m or M is its unparseable reply.
            if "TAG_HTTP_503" in content:
                raise Unavailable("upstream judge 503 outage")
            out_m, out_big_m = _alpaca_outputs(content)
            good_shown_first = "TAG_GOOD_PASS" in out_m or "TAG_LOW_FAIL" in out_big_m
            top = {"Both": -0.1, "The": -2.5} if "TAG_BAD_JSON" in content else {"m" if good_shown_first else "M": 0.0, "Both": -30.0}
            token = next(iter(top))
            return ModelCompletion(
                text=token,
                logprobs=(TokenLogprob(token=token, logprob=top[token], top=top),),
                requested_model="anthropic/err-judge",
                observed_model="anthropic/err-judge",
            )
        if "TAG_BAD_JSON" in content:
            return ModelCompletion(text="not-valid-json{{{", requested_model="anthropic/err-judge", observed_model="anthropic/err-judge")
        if "TAG_HTTP_503" in content:
            raise Unavailable("upstream judge 503 outage")
        if "[The Start of Assistant's Answer]" in content or "<|The Start of Assistant A's Conversation with User|>" in content:
            # MT-Bench ratings 1 and 0 (upstream's regex accepts 0) so the two measured cases average 0.5.
            rating = 1 if "TAG_GOOD_PASS" in content else 0
            return ModelCompletion(text=f"Rating: [[{rating}]]", requested_model="anthropic/err-judge", observed_model="anthropic/err-judge")
        if "** Criteria **\n```" in content:
            # WritingBench: every criterion 10 (score 10) or 1 (score 1).
            return ModelCompletion(
                text=json.dumps({"score": 10 if "TAG_GOOD_PASS" in content else 1, "reason": "r"}),
                requested_model="anthropic/err-judge",
                observed_model="anthropic/err-judge",
            )
        if "<|begin_of_response|>" in content:
            # WildBench scores 10 and 5: wb_score 100 and 0.
            return ModelCompletion(
                text=json.dumps({"strengths": "s", "weaknesses": "w", "score": "10" if "TAG_GOOD_PASS" in content else "5"}),
                requested_model="anthropic/err-judge",
                observed_model="anthropic/err-judge",
            )
        if "<|User Prompt|>" in content:
            a, b = _arena_answers(content)
            verdict = "A>>B" if ("TAG_GOOD_PASS" in a or "TAG_LOW_FAIL" in b) else "B>>A"
            return ModelCompletion(text=f"[[{verdict}]]", requested_model="anthropic/err-judge", observed_model="anthropic/err-judge")
        if "# Response A\n" in content:
            after_a = content.split("# Response A\n", 1)[1]
            resp_a, resp_b = after_a.split("# Response B\n", 1)
            if "TAG_GOOD_PASS" in resp_a or "TAG_LOW_FAIL" in resp_b:
                winner = "A"
            elif "TAG_GOOD_PASS" in resp_b or "TAG_LOW_FAIL" in resp_a:
                winner = "B"
            else:
                winner = "tie"
            return ModelCompletion(
                text=json.dumps({"winner": winner, "reason": "ok"}),
                requested_model="anthropic/err-judge",
                observed_model="anthropic/err-judge",
            )
        good = "TAG_GOOD_PASS" in content
        return ModelCompletion(
            text=json.dumps({"passed": good, "score": 1.0 if good else 0.0, "reason": "ok"}),
            requested_model="anthropic/err-judge",
            observed_model="anthropic/err-judge",
        )

    j_client = _StubModelClient("anthropic/err-judge", _err_judge)

    if bench.task_kind is TaskKind.EPISODE:

        def _ep_solve(case: dataset.Case, env: Any, _m: str, _q: str, _mt: int) -> SolveResult:
            tag = tags[case.id]
            env.reset(int(case.payload["seed"]))
            env.step(f"Turn 1 {tag}")
            env.step(f"Turn 2 {tag}")
            return SolveResult(output=None)

        solver = FunctionSolver(name="err-ep", episode_fn=_ep_solve)
    else:
        solver = FunctionSolver(name="err-gen", generate_fn=lambda c, _r: SolveResult(output={"text": f"Response {tags[c.id]}"}))

    out_dir = tmp_path / f"err_out_{bench.name}"
    sel = benchmark.Selection(test_bench, bdir, out_dir, split=None, ids=tuple(c.id for c in cases), focal_model="openai/focal")
    benchmark.run_portfolio([sel], solver, workers=1, sim_workers=0, role_clients={"judge": j_client})
    sc = benchmark.judged(test_bench, bdir, out_dir, grade_workers=2, role_clients={"judge": j_client})

    # The 2 broken judge calls MUST remain unmeasured ScoringErrors — NEVER coerced to 0.0!
    assert sc.scoring_errors == 2
    assert sc.unmeasured == 2
    assert len(sc.values) == 2
    # The good and the low case measure the metric's two ends (MT-Bench: ratings 1 and 0; AlpacaEval: 100 and 0;
    # WildBench: 100 and 0; WritingBench: 10 and 1).
    both = {alpacaeval_2.BENCHMARK.name: 100.0, wildbench.BENCHMARK.name: 100.0, writingbench.BENCHMARK.name: 11.0}.get(bench.name, 1.0)
    assert sc.metrics[bench.metric].mean == pytest.approx(both / 2)
    # Unmeasured cases bound the mean by the metric's domain: MT-Bench ratings have no upper limit upstream.
    lo, hi = test_bench.scale.limits
    assert sc.bounds == pytest.approx(((both + 2 * lo) / 4, (both + 2 * hi) / 4))

    # Direct grade() also raises ScoringError cleanly on non-JSON / Unavailable judge output.
    ans2 = dataset.key(bdir)[cases[2].id]
    payload2 = (
        {"ticks": 2, "upstream": {"transcript": [{"speaker": "assistant", "text": "TAG_BAD_JSON", "turn": 1, "tick": 0}]}}
        if bench.task_kind is TaskKind.EPISODE
        else {"text": "TAG_BAD_JSON"}
    )
    with roles.using_role_clients({"judge": j_client}), pytest.raises(ScoringError):
        test_bench.grade(cases[2], payload2, ans2)


# -- 7. MT-Bench real 2-turn SimPool multiprocessing + BenchServer HTTP E2E ---------------


@pytest.mark.slow
def test_mt_bench_real_two_turn_sim_pool_multiprocess_and_http_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MT-Bench executes both scripted turns inside spawned SimPool workers with zero host secrets and grades cleanly."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret-must-not-enter-sim-worker")
    monkeypatch.setenv("HF_TOKEN", "hf_host_secret_must_not_enter_sim_worker")

    raw_dir = _write_mt_bench_fixture(tmp_path)
    base_bench = _with_fixture_hashes(mt_bench.BENCHMARK, raw_dir)
    probing_bench = dataclasses.replace(base_bench, make_env=_ProbingMTBenchEnv)
    benchmark.ingest(probing_bench, tmp_path)
    bdir = tmp_path / "mt_bench"

    # Verify MTBenchEnv direct lifecycle guards (step before reset, unknown seed, step after done).
    with dataset.using_data_dir(tmp_path):
        direct_env = mt_bench.MTBenchEnv()
        with pytest.raises(RuntimeError, match="before reset"):
            direct_env.step("early")
        with pytest.raises(KeyError):
            direct_env.reset(999999)
        o0 = direct_env.reset(81)
        assert o0.open_action is True and o0.data["turn"] == 1 and "Turn 1 (writing)" in o0.text
        o1, out1 = direct_env.step("My Turn 1 essay")
        assert not out1.done and o1.open_action is True and o1.data["turn"] == 2 and "Turn 2 (writing)" in o1.text
        o2, out2 = direct_env.step("My Turn 2 bullets")
        assert out2.done and not o2.open_action and o2.progress == 1.0
        with pytest.raises(ValueError, match="already finished"):
            direct_env.step("turn 3 should fail")

    # 1. Real multi-process SimPool(2) run across 4 cases (no counterparty role needed!).
    seen_judge_prompts: list[str] = []

    def _mt_judge(req: ModelRequest) -> ModelCompletion:
        content = str(req.messages[-1]["content"])
        seen_judge_prompts.append(content)
        assert (req.temperature, req.max_tokens) == (0.0, 2048)
        assert "ASSISTANT_TURN_1_PAYLOAD" in content
        if "<|The Start of Assistant A's Conversation with User|>" in content:  # turn 2 sees the whole conversation
            assert "ASSISTANT_TURN_2_PAYLOAD" in content and "Turn 2 (" in content
        else:
            assert "ASSISTANT_TURN_2_PAYLOAD" not in content and "Turn 2 (" not in content
        has_ref = "Gold Turn 1 reference" in content
        return ModelCompletion(
            text=f"The answer is coherent. Rating: [[{9 if has_ref else 8}]]",
            requested_model="anthropic/mt-judge",
            observed_model="anthropic/mt-judge",
        )

    j_client = _StubModelClient("anthropic/mt-judge", _mt_judge)

    def _two_turn_solver(case: dataset.Case, env: Any, _mission: str, _question: str, _max_ticks: int) -> SolveResult:
        obs0 = env.reset(int(case.payload["seed"]))
        assert obs0.open_action is True and obs0.data["turn"] == 1
        assert "Turn 2 (" not in obs0.text
        obs1, out1 = env.step(f"ASSISTANT_TURN_1_PAYLOAD for {case.id}")
        assert not out1.done and obs1.open_action is True and obs1.data["turn"] == 2
        assert "Turn 2 (" in obs1.text
        obs2, out2 = env.step(f"ASSISTANT_TURN_2_PAYLOAD for {case.id}")
        assert out2.done and not obs2.open_action
        return SolveResult(output=None, usage=Usage(requests=2))

    # Pick 4 cases spanning categories both with and without reference answers.
    all_cases = dataset.cases(bdir, split=None)
    chosen_ids = tuple(c.id for c in all_cases if c.payload["category"] in ("writing", "math", "coding", "humanities"))
    assert len(chosen_ids) == 4

    out_mp = tmp_path / "mt_mp_run"
    parent_pid = os.getpid()
    with br.SimPool(2) as sim_pool:
        tally = br.run_portfolio(
            [
                br.Selection(
                    probing_bench,
                    bdir,
                    out_mp,
                    split=None,
                    ids=chosen_ids,
                    focal_model="openai/focal-chat",
                    role_bindings={"judge": j_client.model_id},
                )
            ],
            FunctionSolver(name="mt-2turn", episode_fn=_two_turn_solver),
            workers=2,
            sim_pool=sim_pool,
        )[probing_bench.name]
    assert tally.complete

    recs = benchmark.records(out_mp)
    assert len(recs) == 4
    worker_pids = {int(r.output["upstream"]["worker_pid"]) for r in recs.values()}
    assert worker_pids and parent_pid not in worker_pids
    assert all(int(r.output["upstream"]["leaked_env_count"]) == 0 for r in recs.values())
    assert all(len(declarative.dialogue_transcript(r.output)) == 4 for r in recs.values())

    sc = br.judged(probing_bench, bdir, out_mp, grade_workers=2, role_clients={"judge": j_client})
    assert sc.complete and sc.cases == 4
    # 2 reference categories (math, coding -> 9) + 2 others (writing, humanities -> 8), both turns judged => 8.5.
    assert sc.metrics["score"].mean == pytest.approx(8.5)
    assert sc.upstream == pytest.approx({"score": 8.5, "turn_1": 8.5, "turn_2": 8.5})
    assert len(seen_judge_prompts) == 8

    # 2. BenchServer + BenchClient HTTP 2-turn round-trip (proving Turn 2 stays hidden until Turn 1 completes!).
    sel_http = benchmark.Selection(
        base_bench,
        bdir,
        tmp_path / "mt_http" / "mt_bench",
        split=None,
        ids=(chosen_ids[0],),
        focal_model="openai/focal-chat",
        role_bindings={"judge": j_client.model_id},
    )
    with br.BenchServer([sel_http], sample_count=0, sim_workers=0) as srv, br.BenchClient(srv.benchmark_url("mt_bench")) as client:
        trials = client.trials()
        assert len(trials) == 1
        assert "Turn 2 (" not in json.dumps(trials[0])
        renv = client.open_episode(trials[0]["id"])
        h0 = renv.reset()
        assert h0.open_action is True and h0.data["turn"] == 1
        h1, hout1 = renv.step("ASSISTANT_TURN_1_PAYLOAD via HTTP")
        assert not hout1.done and h1.open_action is True and h1.data["turn"] == 2
        h2, hout2 = renv.step("ASSISTANT_TURN_2_PAYLOAD via HTTP")
        assert hout2.done and not h2.open_action
        renv.finish()
    sc_http = br.judged(base_bench, bdir, sel_http.out, grade_workers=1, role_clients={"judge": j_client})
    want_http = 9.0 if dataset.key(bdir)[chosen_ids[0]]["reference"] else 8.0
    assert sc_http.complete and sc_http.metrics["score"].mean == pytest.approx(want_http)
