"""Shortcut and leakage auditing: what answering without reading scores on a benchmark."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from .benchmark import Benchmark
    from .dataset import Case

_WORD = re.compile(r"[a-z0-9]+")

FORBIDDEN_SPLIT_KEYS: frozenset[str] = frozenset(
    {
        "held_out",
        "kept_out",
        "unseen",
        "split_hint",
        "deciding",
        "official",
        "is_test",
        "is_val",
    }
)

FORBIDDEN_PRIVATE_KEYS: frozenset[str] = frozenset(
    {
        "answer",
        "answers",
        "gold",
        "ground_truth",
        "rubric",
        "label",
        "labels",
        "solution",
        "votes",
        "drafts",
        "generators",
        "bm25_scores",
        "patterns",
        "themes",
        "emp_q",
    }
)


@dataclass(frozen=True)
class Asked:
    """One closed question as an audit sees it."""

    options: tuple[str, ...]
    answer: int
    group: str = ""
    weight: float = 1.0
    worth: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Audit:
    """What not reading scores on a benchmark."""

    scores: Mapping[str, float]
    error: float
    higher_is_better: bool = True

    @property
    def leaks(self) -> dict[str, float]:
        chance = self.scores["chance"]
        if self.higher_is_better:
            return {name: score for name, score in self.scores.items() if name != "chance" and score > chance + 3.0 * self.error}
        return {name: score for name, score in self.scores.items() if name != "chance" and score < chance - 3.0 * self.error}

    @property
    def floor(self) -> float:
        vals = [self.scores["chance"], *self.leaks.values()]
        return max(vals) if self.higher_is_better else min(vals)


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _alike(options: Sequence[str]) -> list[float]:
    sets = [set(_words(option)) for option in options]
    scores = []
    for i, mine in enumerate(sets):
        others = [len(mine & other) / max(1, len(mine | other)) for j, other in enumerate(sets) if j != i]
        scores.append(float(np.mean(others)) if others else 0.0)
    return scores


SHORTCUTS: Mapping[str, Callable[[Sequence[str]], Sequence[float]]] = {
    "first": lambda options: [-float(i) for i in range(len(options))],
    "longest": lambda options: [float(len(option)) for option in options],
    "shortest": lambda options: [-float(len(option)) for option in options],
    "alike": _alike,
}


def pick(scores: Sequence[float]) -> np.ndarray:
    """All probability mass on the highest score, split evenly across ties."""
    array = np.asarray(scores, dtype=np.float64)
    top = array >= array.max() - 1e-12
    return top / top.sum()


def audit(asked: Sequence[Asked]) -> Audit:
    """Compute chance and shortcut scores (positional, length, overlap, habit, word-count)."""
    if not asked:
        raise ValueError("there are no questions to audit")
    weights = np.array([q.weight for q in asked])
    values = [np.asarray(q.worth, dtype=np.float64) if q.worth is not None else np.eye(len(q.options))[q.answer] for q in asked]
    chances = np.array([float(v.mean()) for v in values])
    scores = {"chance": _mean(chances, weights)}
    for name, shortcut in SHORTCUTS.items():
        scores[name] = _mean([float(pick(shortcut(q.options)) @ v) for q, v in zip(asked, values, strict=True)], weights)
    scores["habit"] = _taught(asked, _habit)
    scores["words"] = _taught(asked, _word_model)
    error = math.sqrt(float((weights**2 * chances * (1.0 - chances)).sum())) / float(weights.sum())
    return Audit(scores, error)


def case_id_leaks(cases: Sequence[Any], answers: Mapping[str, Any]) -> list[str]:
    """Detect case.id tokens that predict answers above the within-option-set majority rate."""
    by_optset: dict[tuple[str, ...], list[tuple[Any, str]]] = defaultdict(list)
    for c in cases:
        qs = c.payload.get("questions", ())
        if len(qs) != 1:
            continue
        ans = answers[c.id]
        gold = ans["answers"][0] if isinstance(ans, Mapping) else ans[0]
        opts = qs[0]["options"]
        idx = gold if isinstance(gold, int) else int(np.argmax(gold))
        by_optset[tuple(sorted(opts))].append((c, opts[idx]))
    leaks: list[str] = []
    for optset, rows in by_optset.items():
        if len(rows) < 40:
            continue
        label_counts: Counter[str] = Counter(label for _, label in rows)
        by_token: dict[str, Counter[str]] = defaultdict(Counter)
        for c, label in rows:
            parts = re.split(r"[-_/:]+", c.id)
            tokens = set()
            if len(parts) >= 2:
                tokens.add(f"prefix:{parts[0]}")
                tokens.add(f"suffix:{parts[-1]}")
            for tok in parts:
                if tok and not tok.isdigit():
                    tokens.add(f"part:{tok}")
            for tok in tokens:
                by_token[tok][label] += 1
        majority = max(label_counts.values()) / len(rows)
        for tok, counts in by_token.items():
            n = sum(counts.values())
            if n < 25:
                continue
            top_p = max(counts.values()) / n
            se = math.sqrt(max(majority * (1.0 - majority), 1e-6) / n)
            if top_p > majority + max(0.15, 5.0 * se):
                leaks.append(f"{tok} (n={n}, p={top_p:.3f} vs base={majority:.3f}, opts={len(optset)})")
    return sorted(leaks)


def _mean(values: Sequence[float] | np.ndarray, weights: np.ndarray) -> float:
    return float(np.average(np.asarray(values, dtype=np.float64), weights=weights))


Scorer = Callable[[Sequence[str]], Sequence[float]]


def _worth_of(q: Asked) -> np.ndarray:
    return np.asarray(q.worth, dtype=np.float64) if q.worth is not None else np.eye(len(q.options))[q.answer]


def taught_probs(asked: Sequence[Asked]) -> dict[str, list[np.ndarray]]:
    halves = [[q for q in asked if _half(q) == side] for side in (0, 1)]
    out: dict[str, list[np.ndarray]] = {}
    for name, learn in (("habit", _habit), ("words", _word_model)):
        scorers = (learn(halves[1]), learn(halves[0]))
        out[name] = [pick(scorers[_half(q)](q.options)) for q in asked]
    return out


def _taught(asked: Sequence[Asked], learn: Callable[[Sequence[Asked]], Scorer]) -> float:
    halves = [[q for q in asked if _half(q) == side] for side in (0, 1)]
    hits, weights = [], []
    for train, test in ((halves[0], halves[1]), (halves[1], halves[0])):
        scorer = learn(train)
        hits += [float(pick(scorer(q.options)) @ _worth_of(q)) for q in test]
        weights += [q.weight for q in test]
    return _mean(hits, np.array(weights))


def _habit(train: Sequence[Asked]) -> Scorer:
    right = Counter(q.options[q.answer].strip().lower() for q in train)
    return lambda options: [float(right[option.strip().lower()]) for option in options]


def _word_model(train: Sequence[Asked]) -> Scorer:
    right: Counter[str] = Counter()
    wrong: Counter[str] = Counter()
    for q in train:
        for i, option in enumerate(q.options):
            (right if i == q.answer else wrong).update(_words(option))
    vocabulary = len(set(right) | set(wrong)) + 1
    n_right, n_wrong = sum(right.values()) + vocabulary, sum(wrong.values()) + vocabulary
    return lambda options: [sum(math.log((right[w] + 1) / n_right) - math.log((wrong[w] + 1) / n_wrong) for w in _words(option)) for option in options]


def _half(q: Asked) -> int:
    anchor = q.group or "\x1f".join(q.options)
    return hashlib.blake2b(anchor.encode(), digest_size=1).digest()[0] % 2


# -- Neutral Payload Hygiene, Split Overlaps, and Benchmark Diagnostics --------------------


def _finite(val: float | None) -> float | None:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return float(val)


def lint_payloads(cases: Sequence[Case]) -> list[str]:
    """Flag forbidden split-hint or private-leak keys in `payload`, `payload['data']`, and list-of-dict elements."""
    if not cases:
        return []
    hits: Counter[tuple[str, str]] = Counter()

    def _check_mapping(mapping: Mapping[str, Any], prefix: str, seen_case: set[tuple[str, str]]) -> None:
        for raw_key, child in mapping.items():
            key = str(raw_key).lower()
            loc = f"{prefix}.{raw_key}" if prefix else str(raw_key)
            if key in FORBIDDEN_SPLIT_KEYS:
                seen_case.add(("split", loc))
            if key in FORBIDDEN_PRIVATE_KEYS:
                seen_case.add(("private", loc))
            _walk(child, loc, seen_case)

    def _walk(value, loc, seen_case):
        if isinstance(value, Mapping):
            _check_mapping(value, loc, seen_case)
        elif isinstance(value, (list, tuple)):
            for child in value:
                _walk(child, loc + "[]", seen_case)

    for case in cases:
        seen_case: set[tuple[str, str]] = set()
        _walk(case.payload, "payload", seen_case)
        for tag in seen_case:
            hits[tag] += 1

    total = len(cases)
    return [
        f"forbidden {category} key {loc!r} in {count}/{total} case(s)"
        for (category, loc), count in sorted(hits.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    ]


def split_overlaps(cases: Sequence[Case]) -> tuple[int, int]:
    """Count groups and content present on more than one split, including vault."""
    from . import dataset

    groups = defaultdict(set)
    contents = defaultdict(set)
    for case in cases:
        if case.group:
            groups[case.group].add(case.split)
        contents[dataset.public_content(case.payload)].add(case.split)
    return sum(len(v) > 1 for v in groups.values()), sum(len(v) > 1 for v in contents.values())


class BaselineResult(BaseModel):
    """Evaluation summary of one declared pure-code reference baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    n_cases: int
    mean: float | None = None
    skill: float | None = None
    effective_skill: float | None = None
    error: str = ""


class BenchmarkProfile(BaseModel):
    """Neutral diagnostic profile of one benchmark: geometry, floors, baselines, hygiene, and provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark: str
    area: str
    kind: str
    metric: str
    higher_is_better: bool
    ingested: bool
    splits: dict[str, int] = {}
    total_cases: int = 0
    max_ticks: int = 0
    option_width_min: int | None = None
    option_width_median: float | None = None
    option_width_max: int | None = None
    questions_per_case_median: float | None = None
    scale_floor: float | None = None
    scale_ceiling: float
    effective_floor: float | None = None
    effective_floor_source: str = ""
    audit_scores: dict[str, float] = {}
    baselines: tuple[BaselineResult, ...] = ()
    best_code_skill: float | None = None
    best_code_effective_skill: float | None = None
    case_id_leaks: tuple[str, ...] = ()
    group_overlap: int = 0
    content_overlap: int = 0
    payload_hygiene_issues: tuple[str, ...] = ()
    upstream_provenance: str = ""
    upstream_repo: str = ""
    upstream_commit: str = ""
    upstream_pinned: bool = False
    licence: str = ""
    notes: tuple[str, ...] = ()


def _closed_climatology(bench: Benchmark, cases: Sequence[Case], answers: Mapping[str, Any]) -> dict[str, float]:
    """Compute climatology floors for closed benchmarks (binary Brier base-rate/stratified, or majority class)."""
    from . import closed

    out: dict[str, float] = {}
    if not cases:
        return out

    # 1. Binary Brier climatology: overall p_bar * (1 - p_bar) and public per-source/basin/band climatology.
    if bench.metric == "brier" and not bench.scale.higher_is_better:
        is_single_binary = all(
            len(c.payload.get("questions", ())) == 1 and len(c.payload["questions"][0]["options"]) == 2
            for c in cases
        )
        if is_single_binary:
            ys = [1.0 if closed.best_index(closed.answers_of(answers[c.id])[0], 2) == 0 else 0.0 for c in cases]
            p_bar = float(np.mean(ys))
            const_probs = {"probs": [[p_bar, 1.0 - p_bar]], "declined": []}
            overall = [float(bench.grade(c, const_probs, answers[c.id])[bench.metric]) for c in cases]
            out["climatology"] = float(np.mean(overall))

            for skey in ("source", "basin", "band"):
                groups: dict[str, list[int]] = defaultdict(list)
                for idx, c in enumerate(cases):
                    data = c.payload.get("data")
                    if isinstance(data, Mapping):
                        val = data.get(skey)
                        if val is not None and str(val).strip():
                            groups[str(val).strip()].append(idx)
                covered = sum(len(idxs) for idxs in groups.values())
                if len(groups) >= 2 and covered == len(cases) and len(groups) <= max(2, len(cases) // 2):
                    group_p = {
                        g: (float(np.mean([ys[i] for i in idxs])) if len(idxs) >= 2 else p_bar)
                        for g, idxs in groups.items()
                    }
                    vals = []
                    for c in cases:
                        gval = str(c.payload["data"][skey]).strip()
                        pg = group_p[gval]
                        vals.append(float(bench.grade(c, {"probs": [[pg, 1.0 - pg]], "declined": []}, answers[c.id])[bench.metric]))
                    out[f"climatology:{skey}"] = float(np.mean(vals))
        return out

    # 2. Classification / `correct` majority-class climatology when options share a common label vocabulary.
    if bench.metric == "correct" and bench.scale.higher_is_better:
        gold_counts: Counter[str] = Counter()
        opt_sets: list[set[str]] = []
        for c in cases:
            qs = c.payload.get("questions", ())
            gold = closed.answers_of(answers[c.id])
            for k, q in enumerate(qs):
                norm_opts = [str(o).strip().lower() for o in q["options"]]
                opt_sets.append(set(norm_opts))
                g_idx = closed.best_index(gold[k], len(norm_opts))
                gold_counts[norm_opts[g_idx]] += 1
        if gold_counts and opt_sets:
            modal_label = sorted(gold_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            coverage = sum(1 for s in opt_sets if modal_label in s) / len(opt_sets)
            if coverage >= 0.5:
                vals = []
                for c in cases:
                    probs: list[list[float]] = []
                    for q in c.payload.get("questions", ()):
                        norm_opts = [str(o).strip().lower() for o in q["options"]]
                        matches = [i for i, opt in enumerate(norm_opts) if opt == modal_label]
                        if matches:
                            row = [1.0 / len(matches) if i in matches else 0.0 for i in range(len(norm_opts))]
                        else:
                            row = [1.0 / len(norm_opts)] * len(norm_opts)
                        probs.append(row)
                    vals.append(float(bench.grade(c, {"probs": probs, "declined": []}, answers[c.id])[bench.metric]))
                out["climatology"] = float(np.mean(vals))
    return out


def _best_floor(candidates: Mapping[str, float], scale: Any) -> tuple[float, str]:
    """Select the strongest zero-information floor from `candidates` via `score.effective_floor`."""
    from . import score

    best_val = score.effective_floor(scale, *candidates.values())
    if best_val is None:
        raise ValueError("no finite floor candidates")
    winners = [name for name, val in candidates.items() if abs(val - best_val) <= 1e-12]
    if "chance" in winners:
        return float(candidates["chance"]), "chance"
    chosen = sorted(winners)[0]
    return float(candidates[chosen]), chosen


def _eval_work(
    bench: Benchmark,
    work: Callable[[Case], Any],
    cases: Sequence[Case],
    answers: Mapping[str, Any],
    workers: int,
) -> tuple[float | None, int, str]:
    """Run zero-cost `work` over `cases` and grade `bench.metric`, returning `(mean, n_graded, error)`."""
    if not cases:
        return None, 0, ""

    def _one(case: Case) -> float:
        res = work(case)
        graded = bench.grade(case, res.output, answers.get(case.id))
        return float(graded[bench.metric])

    eff_workers = min(max(1, workers), bench.max_parallel) if bench.max_parallel > 0 else max(1, workers)
    try:
        if eff_workers <= 1 or len(cases) <= 1:
            vals = [_one(c) for c in cases]
        else:
            parent_ctx = contextvars.copy_context()
            with ThreadPoolExecutor(max_workers=min(eff_workers, len(cases)), thread_name_prefix="benchrunner-diag") as pool:
                vals = list(pool.map(lambda c: parent_ctx.copy().run(_one, c), cases))
    except Exception as exc:
        return None, 0, f"{type(exc).__name__}: {exc}"
    finite = [v for v in vals if not (math.isnan(v) or math.isinf(v))]
    return (float(np.mean(finite)) if finite else None), len(finite), ""


def diagnose_benchmark(
    bench: Benchmark,
    data_root: Path,
    *,
    run_baselines: bool = True,
    episode_limit: int = 5,
    closed_limit: int = 0,
    workers: int = 8,
) -> BenchmarkProfile:
    """Build a neutral diagnostic `BenchmarkProfile` without crashing on missing data or optional deps."""
    from . import dataset, episode, pool, score
    from .types import Misconfigured, TaskKind

    notes: list[str] = []

    up = bench.upstream
    up_prov = up.provenance.value if up is not None else ""
    up_repo = up.repo if up is not None else ""
    up_commit = (up.commit or up.dataset_revision) if up is not None else ""
    up_pinned = bool(up is not None and (up.commit or up.dataset_revision or up.image_digest))

    if bench.scorer_note:
        # The note lists what still differs from upstream; the provenance class stays the pin's own.
        notes.append(bench.scorer_note)
    if up and up_prov == "upstream_derived" and not up.commit:
        notes.append("No upstream code revision available for parity review")
        up_pinned = False

    ready = True
    check_ready = getattr(bench, "check_ready", None)
    if check_ready is not None:
        try:
            with dataset.using_data_dir(data_root):
                check_ready()
        except (Misconfigured, ImportError) as exc:
            ready = False
            notes.append(f"not ready: {exc}")

    directory = data_root / bench.name
    if not (directory / dataset.MANIFEST).is_file() or not (directory / dataset.ITEMS).is_file():
        notes.append("not ingested")
        eff_floor = 0.0 if bench.scale.floor is None else float(bench.scale.floor)
        return BenchmarkProfile(
            benchmark=bench.name,
            area=bench.area,
            kind=bench.task_kind.value,
            metric=bench.metric,
            higher_is_better=bench.scale.higher_is_better,
            ingested=False,
            max_ticks=bench.max_ticks,
            scale_floor=_finite(bench.scale.floor),
            scale_ceiling=float(bench.scale.ceiling),
            effective_floor=_finite(eff_floor),
            effective_floor_source="scale_floor",
            upstream_provenance=up_prov,
            upstream_repo=up_repo,
            upstream_commit=up_commit,
            upstream_pinned=up_pinned,
            licence=bench.licence,
            notes=tuple(notes),
        )

    m = dataset.manifest(directory)
    all_cases = dataset.cases(directory, split=None)
    answers: Mapping[str, Any] = dataset.key(directory) if (directory / dataset.KEY).is_file() else {}
    total_cases = len(all_cases)
    group_ov, content_ov = split_overlaps(all_cases)
    hygiene = tuple(lint_payloads(all_cases))

    opt_min: int | None = None
    opt_med: float | None = None
    opt_max: int | None = None
    q_med: float | None = None
    id_leaks: tuple[str, ...] = ()
    audit_scores: dict[str, float] = {}
    eff_floor: float | None = None
    eff_source = "scale_floor"

    kind = bench.task_kind
    dev_cases = [c for c in all_cases if c.split == "dev"] or list(all_cases)

    ep_cases = (dev_cases[:episode_limit] if episode_limit > 0 else dev_cases) if kind is TaskKind.EPISODE else []
    diag_eff_workers = min(max(1, workers), bench.max_parallel) if bench.max_parallel > 0 else max(1, workers)
    use_ep_pool = kind is TaskKind.EPISODE and ready and len(ep_cases) > 0 and pool.resolve_env_spec(bench) is not None
    diag_sim_n = pool.recommended_sim_workers(diag_eff_workers, len(ep_cases)) if use_ep_pool else 0
    diag_pool_ctx: contextlib.AbstractContextManager[pool.SimPool | None] = (
        pool.SimPool(diag_sim_n) if diag_sim_n > 0 else contextlib.nullcontext(None)
    )

    with diag_pool_ctx as diag_pool:
        if kind is TaskKind.CLOSED:
            widths = [len(q["options"]) for c in all_cases for q in c.payload.get("questions", ())]
            qcounts = [len(c.payload.get("questions", ())) for c in all_cases]
            if widths:
                opt_min = int(min(widths))
                opt_med = float(np.median(widths))
                opt_max = int(max(widths))
            if qcounts:
                q_med = float(np.median(qcounts))
            if answers:
                id_leaks = tuple(case_id_leaks(all_cases, answers))
                if bench.audit is not None and all_cases:
                    audit_res = bench.audit(all_cases, answers)
                    audit_scores = {k: float(v) for k, v in audit_res.scores.items() if _finite(float(v)) is not None}
                audit_scores.update(_closed_climatology(bench, all_cases, answers))
                if audit_scores:
                    eff_floor, eff_source = _best_floor(audit_scores, bench.scale)
                    strongest = score.effective_floor(bench.scale, bench.scale.floor, eff_floor)
                    if strongest is not None and not math.isclose(strongest, eff_floor, abs_tol=1e-12):
                        eff_floor, eff_source = strongest, "scale_floor"
            if eff_floor is None:
                eff_floor = 0.0 if bench.scale.floor is None else float(bench.scale.floor)
                eff_source = "scale_floor"
        elif kind is TaskKind.EPISODE:
            if ready and ep_cases:
                try:
                    uninf_work = bench.work_for(episode.uninformed_episode_solver(), data_root=data_root, sim_pool=diag_pool)
                    u_mean, _, u_err = _eval_work(bench, uninf_work, ep_cases, answers, workers=workers)
                except (Misconfigured, ImportError) as exc:
                    u_mean, u_err = None, str(exc)
                if u_mean is not None and not u_err:
                    eff_floor = score.effective_floor(bench.scale, bench.scale.floor, u_mean)
                    if eff_floor is not None and math.isclose(eff_floor, u_mean, abs_tol=1e-12):
                        eff_source = "uninformed_episode"
                    else:
                        if eff_floor is None:
                            eff_floor = 0.0
                        eff_source = "scale_floor"
                else:
                    if u_err:
                        notes.append(f"uninformed episode failed: {u_err}")
                    eff_floor = 0.0 if bench.scale.floor is None else float(bench.scale.floor)
                    eff_source = "scale_floor"
            else:
                eff_floor = 0.0 if bench.scale.floor is None else float(bench.scale.floor)
                eff_source = "scale_floor"
        else:
            eff_floor = 0.0 if bench.scale.floor is None else float(bench.scale.floor)
            eff_source = "scale_floor"

        baseline_results: list[BaselineResult] = []
        if run_baselines and bench.baselines:
            if kind is TaskKind.EPISODE:
                eval_cases = ep_cases
            elif closed_limit > 0:
                eval_cases = dev_cases[:closed_limit]
            else:
                eval_cases = dev_cases
            nominal_floor = bench.scale.floor if bench.scale.floor is not None else audit_scores.get("chance")
            for bname in sorted(bench.baselines):
                if kind is TaskKind.EPISODE and not ready:
                    baseline_results.append(BaselineResult(name=bname, n_cases=0, error="benchmark not ready"))
                    continue
                try:
                    work = bench.work_for(None, data_root=data_root, baseline=bname, sim_pool=diag_pool)
                    b_mean, n_graded, b_err = _eval_work(bench, work, eval_cases, answers, workers=workers)
                except Exception as exc:
                    b_mean, n_graded, b_err = None, 0, f"{type(exc).__name__}: {exc}"
                b_skill = _finite(bench.scale.skill(b_mean, nominal_floor)) if b_mean is not None else None
                b_eff_skill = _finite(bench.scale.skill(b_mean, eff_floor)) if (b_mean is not None and eff_floor is not None) else None
                baseline_results.append(
                    BaselineResult(
                        name=bname,
                        n_cases=n_graded,
                        mean=_finite(b_mean),
                        skill=b_skill,
                        effective_skill=b_eff_skill,
                        error=b_err,
                    )
                )

    code_skills = [b.skill for b in baseline_results if b.skill is not None]
    code_eff_skills = [b.effective_skill for b in baseline_results if b.effective_skill is not None]
    best_code_skill = max(code_skills) if code_skills else None
    best_code_eff_skill = max(code_eff_skills) if code_eff_skills else None

    return BenchmarkProfile(
        benchmark=bench.name,
        area=bench.area,
        kind=kind.value,
        metric=bench.metric,
        higher_is_better=bench.scale.higher_is_better,
        ingested=True,
        splits=dict(m.splits),
        total_cases=total_cases,
        max_ticks=bench.max_ticks,
        option_width_min=opt_min,
        option_width_median=_finite(opt_med),
        option_width_max=opt_max,
        questions_per_case_median=_finite(q_med),
        scale_floor=_finite(bench.scale.floor),
        scale_ceiling=float(bench.scale.ceiling),
        effective_floor=_finite(eff_floor),
        effective_floor_source=eff_source,
        audit_scores=audit_scores,
        baselines=tuple(baseline_results),
        best_code_skill=_finite(best_code_skill),
        best_code_effective_skill=_finite(best_code_eff_skill),
        case_id_leaks=id_leaks,
        group_overlap=group_ov,
        content_overlap=content_ov,
        payload_hygiene_issues=hygiene,
        upstream_provenance=up_prov,
        upstream_repo=up_repo,
        upstream_commit=up_commit,
        upstream_pinned=up_pinned,
        licence=bench.licence,
        notes=tuple(notes),
    )


def format_diagnostics_markdown(profiles: Sequence[BenchmarkProfile]) -> str:
    """Format diagnostic `BenchmarkProfile`s as a concise Markdown table plus issue notes."""
    lines = [
        "| area | benchmark | kind | cases | metric | scale_floor | eff_floor | code_skill | eff_skill | hygiene | pinned |",
        "| :-- | :-- | :-- | --: | :-- | --: | --: | --: | --: | --: | :-- |",
    ]
    notes: list[str] = []
    for p in profiles:
        cases_str = str(p.total_cases) if p.ingested else "-"
        sf_str = f"{p.scale_floor:.3f}" if p.scale_floor is not None else "-"
        ef_str = f"{p.effective_floor:.3f} ({p.effective_floor_source})" if p.effective_floor is not None else "-"
        cs_str = f"{p.best_code_skill:+.3f}" if p.best_code_skill is not None else "-"
        es_str = f"{p.best_code_effective_skill:+.3f}" if p.best_code_effective_skill is not None else "-"
        hyg_n = len(p.payload_hygiene_issues) + len(p.case_id_leaks) + p.group_overlap + p.content_overlap
        pin_str = "yes" if p.upstream_pinned else "no"
        lines.append(
            f"| {p.area or '-'} | {p.benchmark} | {p.kind} | {cases_str} | {p.metric} | {sf_str} | "
            f"{ef_str} | {cs_str} | {es_str} | {hyg_n} | {pin_str} |"
        )
        detail: list[str] = []
        if p.group_overlap:
            detail.append(f"group_overlap={p.group_overlap}")
        if p.content_overlap:
            detail.append(f"content_overlap={p.content_overlap}")
        if p.case_id_leaks:
            detail.append(f"case_id_leaks={len(p.case_id_leaks)}")
        if p.payload_hygiene_issues:
            detail.append("hygiene: " + "; ".join(p.payload_hygiene_issues))
        for b in p.baselines:
            if b.error:
                detail.append(f"baseline {b.name} error: {b.error}")
        detail.extend(p.notes)
        if detail:
            notes.append(f"- **{p.benchmark}**: " + "; ".join(detail))
    if notes:
        lines.append("")
        lines.extend(notes)
    return "\n".join(lines)
