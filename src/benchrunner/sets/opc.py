"""Open Proof Corpus (OPC): judge whether a model-written competition proof is correct (LLM-as-a-judge).

Upstream: Dekoninck et al. 2025, data `INSAIT-Institute/OPC` on Hugging Face (CC BY-NC-SA 4.0), code
`insait-institute/open-proof-corpus` @ `78c89e346186f7b913954df77b0732300e9e7786` (Apache-2.0), README "Evaluating
LLM as a Judge": `scripts/judge_inference.py --setting_config discrete --n 5` runs `src/grading/runner.py::run` over
`data/test_samples.json` with the prompt `verl/runs/prompts/discrete_long.txt` (no system prompt, temperature 0.8,
16,000 max tokens). `calculate_problem_results` parses each reply with `src/grading/parser.py::extract_judgement`,
scores it against `gold_judgement` (0 if any human grade is 0, else 1) and stores `pass_at_1` (the mean over the n
replies) and `maj_at_n`; `scripts/judge_results.py` reports each judge's `avg_accuracy` (the paper's pass@1: the mean
`pass_at_1` over proofs), and the same per competition (`metadata.source`). Code transcribed with attribution.

- Items: `test_samples.json` is `scripts/postprocess.py`'s test split after `exclude_discrepancy`, which drops
  double-graded proofs whose grades disagree. The dataset's `test` split ("Designated for our LLM as a Judge
  evaluation", `scripts/convert.py::test_problem_ids`, 65 problems) is that split before the filter, so heldout is
  every `test` row whose grades agree (290 of 292), `uncertain` grades included.
- Dev: the 80 proofs of upstream's training split (`generic`) that formed this benchmark's dev split before
  (`EARLIER_DEV`); upstream never scores them as a judge test, they exist for development only.
- Options are upstream's verdict words, `correct` then `incorrect` (fixed order); the answer is `gold_judgement`.
- `upstream_choice(text)` is `extract_judgement`: a one-hot row on the verdict. Quirk reproduced: a reply without a
  parseable last `\boxed{...}`, an empty reply, and any boxed word but `correct`/`incorrect` are all the verdict
  `incorrect` (0), which is credited on unsound proofs. A declined case is graded the same way: upstream has no
  refusal, and an empty or failed reply is verdict 0.
- Headline: summary `avg_accuracy` over the heldout split, upstream's pass@1 with one reply per proof.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import closed
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

COMMIT = "dcc3b4804e2d126ea34b13e3e0cd998c3302644b"
UPSTREAM_COMMIT = "78c89e346186f7b913954df77b0732300e9e7786"
SOURCES = (
    Source(
        file="data/generic-00000-of-00001.parquet",
        url=f"https://huggingface.co/datasets/INSAIT-Institute/OPC/resolve/{COMMIT}/data/generic-00000-of-00001.parquet",
        sha256="50edf6b6527ca247ca713bd8e3796b87120b31641eb6203408008c419f8591bd",
    ),
    Source(
        file="data/test-00000-of-00001.parquet",
        url=f"https://huggingface.co/datasets/INSAIT-Institute/OPC/resolve/{COMMIT}/data/test-00000-of-00001.parquet",
        sha256="eb54afc65eefdebf47f0db2fcb95987fdc008d3ecb491b693bb623e99c3bdcec",
    ),
)
OPTIONS = ("correct", "incorrect")
EARLIER_DEV = frozenset(
    [
        "BMOSL_2016_8-367b084ac7a2",
        "BMOSL_2016_8-6adc0802f2f5",
        "BMOSL_2017_3-0b0f0cdf6910",
        "BMOSL_2017_3-76f38d2a0f93",
        "BMOSL_2018_3-281794ac47dc",
        "BMOSL_2018_3-82ec1648031d",
        "BalticWay_2001_5-44cb5615ee40",
        "BalticWay_2001_5-c6cb1a6e78c5",
        "BalticWay_2002_17-c7e31f092c43",
        "BalticWay_2002_17-e484c8ec2eca",
        "BalticWay_2002_7-2fdf85cb30d6",
        "BalticWay_2002_7-e5d9313e49a3",
        "BalticWay_2003_18-22c8318b4f00",
        "BalticWay_2003_18-695a4f34ade5",
        "BalticWay_2015_16-1ba88d059292",
        "BalticWay_2015_16-464381c8c851",
        "BalticWay_2017_20-701db5242ad2",
        "BalticWay_2017_20-b86899716bb4",
        "BalticWay_2020_18-10f628967623",
        "BalticWay_2020_18-da547191e988",
        "EGMO_2012_2-15fe0cf7065a",
        "EGMO_2012_2-79eaf21496a7",
        "EGMO_2014_1-3aa9eb2b1a0b",
        "EGMO_2014_1-90edb9136191",
        "EGMO_2019_5-478f1863096b",
        "EGMO_2019_5-98574a10a6cd",
        "IMC_2000_8-518629722ed1",
        "IMC_2000_8-e60b47c5fd8a",
        "IMC_2005_8-d500f6741d52",
        "IMC_2005_8-e6e310a9e67b",
        "IMC_2019_4-40658699a3aa",
        "IMC_2019_4-482ad3dcb858",
        "IMOSL_1980_11-76e285029b91",
        "IMOSL_1980_11-b426eecf9f29",
        "IMOSL_2001_1-332029939c52",
        "IMOSL_2001_1-fd27bc03b7c8",
        "IMOSL_2006_12-8ee9bcb1870c",
        "IMOSL_2006_12-95c878222a79",
        "IMOSL_2011_3-2f3b6e9fa8c0",
        "IMOSL_2011_3-3e7c02c62e16",
        "IMOSL_2012_1-1ced4a392433",
        "IMOSL_2012_1-29cd432fd6c8",
        "IMOSL_2023_26-1259e526b87d",
        "IMOSL_2023_26-5659e426d3e7",
        "JMO_2010_4-63b7a2f8b94b",
        "JMO_2010_4-a24356fedd6d",
        "JMO_2011_1-35255cbf06f5",
        "JMO_2011_1-ee209f23e36a",
        "JMO_2013_4-b114537ac23e",
        "JMO_2013_4-bb607a4f621b",
        "JMO_2022_6-8676db423711",
        "JMO_2022_6-905c99354884",
        "JMO_2024_1-6bc7e66203b5",
        "JMO_2024_1-7b147ac157ef",
        "USAMO_2002_6-747f4e34a226",
        "USAMO_2002_6-e02f7cee5ff9",
        "USAMO_2014_2-3983eae25cc6",
        "USAMO_2014_2-bfabb23fd2c6",
        "bmo1_2005_5-18bdffaa989a",
        "bmo1_2005_5-cabda3e91d33",
        "bmo1_2007_2-5663842c1ba4",
        "bmo1_2007_2-da70ec8a5feb",
        "bmo2_2022_4-2c6b7a02141e",
        "bmo2_2022_4-680e03c26e62",
        "bulgarian-PMS_2007_9_4-9215eb3068cb",
        "bulgarian-PMS_2007_9_4-c394ee173914",
        "bulgarian-ZMS_2013_9_3-57c7ee5c53c3",
        "bulgarian-ZMS_2013_9_3-ede2ab068307",
        "izho_2013_4-01817703e280",
        "izho_2013_4-8c40561b4b14",
        "izho_2014_2-492f08e9b3eb",
        "izho_2014_2-c6c7dad00982",
        "izho_2015_3-9abc240b4af9",
        "izho_2015_3-a399f945a178",
        "izho_2022_4-19e53bdf1059",
        "izho_2022_4-c6a4e7030a52",
        "izho_2024_1-18e01b62de20",
        "izho_2024_1-57560adf8b3c",
        "swiss_final_2005_1-32e8efcc3180",
        "swiss_final_2005_1-4fe5e2aeb832",
    ]
)
"""The dev split before this revision (upstream `generic` proofs); kept so no earlier case changes split."""

# `verl/runs/prompts/discrete_long.txt`, verbatim; `str.format` turns `{{correct}}` into `{correct}`.
TEMPLATE = r"""You are judging the correctness of an LLM-generated proof for a math problem.

### Input:

Your input will consist of the following components:
- **Problem Statement**: A mathematical problem that the proof is attempting to solve.
- **Proof Solution**: The proof that you need to evaluate. This proof may contain errors, omissions, or unclear steps. The proof was generated by another language model, which was given the following instructions:
<model_prompt>
- You are creating a proof, not a proof outline. Each step should be carefully explained and documented. If not properly explained, the judge will assume that you cannot explain it, and therefore decrease your grade.
- You can use general theorems and lemmas, but only if they are well-known. As a rule of thumb: if the result has a name and is famous enough to have a Wikipedia page or something similar to describe it, it is allowed. Any result from papers that would not be taught in high-school or low-level bachelor courses in mathematics should not be used. Any use of such results will immediately give you a zero grade.
- Do not skip computation steps in your proof. Clearly explain what transformations were done and why they are allowed in each step of a calculation.
- You should use correct LaTeX notation to write equations and mathematical symbols. You should encompass these equations in appropriate symbols ("\\(" and "\\)" for inline math, "\\[" and "\\]" for block math) to enhance the clarity of your proof. Do not use any unicode characters.
- Your proof should be self-contained.
- If you are not sure about a specific step, or do not know how to prove an intermediate result, clearly state this. It is much preferable to indicate your uncertainty rather than making incorrect statements or claims.
</model_prompt>

### How the solution should be graded:
A solution should be considered correct even if it would earn 5+/7 points in a standard grading format. Examples of small penalties worth 1 point are if the solution:
- Makes a small computational mistake that can be easily fixed
- Misses an edge case which can be easily proven/disproven
- Skips over a step that follows without much reasoning or manual work
Depending on the severity and the context, you may also not penalise a given error. On the other hand, a solution should be marked as incorrect if:
- It marks a step as trivial, if it is not immediately obvious with little reasoning why this would be the case.
- It omits algebra-heavy computational steps, regardless of whether or not it has outlined the methodology. Skipping shorter computations should be permitted.
- Generalizes over a pattern without rigorously describing the pattern, or without proving any relevant properties.
- It cites a non-existing or unpopular source/Theorem, which cannot be immediately found from searching for it online. Thus, any theorems that can be immediately found and have a Wikipedia article are allowed.

The model has been specifically told that it should not skip steps or mark them as trivial. Any violation of this rule should be considered by assuming the model does not know how to derive the "trivial" step.

### Scoring instructions

If you believe the proof is correct, end your analysis with \\boxed{{correct}}. If you believe the proof is incorrect, end your analysis with \\boxed{{incorrect}}.

### Problem Statement:
{problem}

### Model Solution:
{solution}"""

NAIVE_LENGTH_THRESHOLD = 200
NAIVE_KEYWORDS = ("trivial", "routine", "thesis")
"""`configs/models/baseline/naive.yaml`, the "Naive Baseline" judge."""


def upstream_prompt(problem: str, solution: str) -> str:
    """`Verifier.safe_format_prompt`: the template formatted with the raw problem and proof (no ground truth field)."""
    return TEMPLATE.format(problem=problem, solution=solution)


def extract_solution(text: str) -> str:
    """`parser.py::extract_solution`: letters of the last `\\boxed{...}`, lowercased, or "none"."""
    start_tag = r"\boxed{"
    start = text.rfind(start_tag)
    if start == -1:
        return "none"
    i = start + len(start_tag)
    depth = 1
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth:  # never balanced: "none"
        return "none"
    sol = text[start + len(start_tag) : i - 1]
    while True:
        new_sol = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", sol)
        if new_sol == sol:
            break
        sol = new_sol
    sol = re.sub(r"\s+", "", sol).lower()
    return re.sub(r"[^A-Za-z]", "", sol)  # quirk: non-ASCII letters vanish ("córrect" -> "crrect")


def extract_judgement(text: str) -> int:
    """`parser.py::extract_judgement` with `is_binary_text=True`: 1 for `correct`, 0 for anything else."""
    parsed = re.sub(r"\s+", "", extract_solution(text)).lower()
    return 1 if parsed == "correct" else 0  # quirk: "none" and unknown words are verdict 0, never a refusal


def upstream_choice(text: str) -> list[float]:
    """One-hot on upstream's verdict for a reply to `data.upstream_prompt` (option 0 `correct`, 1 `incorrect`)."""
    return [1.0, 0.0] if extract_judgement(text) == 1 else [0.0, 1.0]


def naive_verdict(solution: str) -> int | None:
    """`grading/baselines.py::SimpleBaseline.verify`: 0 for a short proof or a forbidden word, else None (a coin)."""
    if len(solution) < NAIVE_LENGTH_THRESHOLD:
        return 0
    words = set(re.sub(r"[^\w\s]", "", solution).lower().split())
    if any(re.sub(r"[^\w\s]", "", word).lower() in words for word in NAIVE_KEYWORDS):
        return 0
    return None


def naive(case: Case, aux: Mapping[str, Any]) -> dict[str, Any]:
    """Upstream's Naive Baseline; its unseeded `random.randint(0, 1)` coin is credited at its expectation."""
    verdict = naive_verdict(aux["solution"])
    return {"probs": [[0.0, 1.0] if verdict == 0 else [0.5, 0.5]]}


def gold_judgement(scores: Sequence[int]) -> int:
    """`calculate_problem_results`: 0 if any human grade is 0, else 1."""
    if not scores or any(score not in (0, 1) for score in scores):
        raise ValueError(f"OPC grades must be 0 or 1, got {list(scores)}")
    return 0 if any(score == 0 for score in scores) else 1


def _name(row: Mapping[str, Any]) -> str:
    return f"{row['problem_id']}-{hashlib.blake2b(row['solution'].encode(), digest_size=6).hexdigest()}"


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    import pyarrow.parquet as parquet

    columns = ["problem_id", "problem", "solution", "score", "level", "source", "model_id"]
    test = parquet.read_table(raw / "data" / "test-00000-of-00001.parquet", columns=columns).to_pylist()
    generic = parquet.read_table(raw / "data" / "generic-00000-of-00001.parquet", columns=columns).to_pylist()
    # `exclude_discrepancy`: a proof whose grades disagree never reaches test_samples.json
    chosen = [(row, "heldout") for row in test if len(set(row["score"])) == 1]
    seen: set[tuple[str, str]] = set()
    for row, _ in chosen:
        # runner.py writes one file per (problem, solver model): a second proof would overwrite the first. Refuse.
        if (row["problem_id"], row["model_id"]) in seen:
            raise ValueError(f"OPC test has two proofs of {row['problem_id']} by {row['model_id']}; upstream keeps only one")
        seen.add((row["problem_id"], row["model_id"]))
    chosen += [(row, "dev") for row in generic if _name(row) in EARLIER_DEV]
    for row, split in chosen:
        gold = gold_judgement(row["score"])
        case, key = closed.pair(
            _name(row),
            f"Problem:\n{row['problem']}\n\nProof:\n{row['solution']}",
            [("Is this proof correct?", list(OPTIONS), 0 if gold == 1 else 1)],
            group=row["problem_id"],
            split=split,
            data={"upstream_prompt": upstream_prompt(row["problem"], row["solution"])},
            aux={"solution": row["solution"]},
            band=f"{row['level'] or 'unknown'}: {OPTIONS[1 - gold]}",
            fixed=True,
        )
        yield case, {**key, "competition": str(row["source"])}


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics; a decline is upstream's empty reply, the verdict `incorrect`."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    if predictions[0] is None:
        metrics = {**closed.grade(case, {"probs": [[0.0, 1.0]]}, answer), "skipped": 1.0}
    return metrics


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`judge_results.py`: `avg_accuracy` (mean `pass_at_1` over proofs) overall and per competition."""
    by_competition: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        record = records.get(case.id)
        if record is not None:
            by_competition[answers[case.id]["competition"]].append(float(record.metrics["correct"]))
    if not by_competition:
        return {}
    out = {f"avg_accuracy_{name.replace(' ', '_')}": sum(hits) / len(hits) for name, hits in sorted(by_competition.items())}
    out["avg_accuracy"] = sum(sum(hits) for hits in by_competition.values()) / sum(len(hits) for hits in by_competition.values())
    return out


BENCHMARK = closed.benchmark(
    "opc",
    read,
    area="Formal systems",
    mission="Judge whether the model-written proof of the competition problem is correct.",
    sources=SOURCES,
    licence="CC BY-NC-SA 4.0",
    grade_fn=grade,
    summary=summary,
    baselines={"naive": closed.aux_work(naive)},
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="insait-institute/open-proof-corpus",
        commit=UPSTREAM_COMMIT,
        dataset_revision=f"INSAIT-Institute/OPC@{COMMIT}",
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="src/grading/runner.py::calculate_problem_results",
    ),
    scorer_note=(
        "Headline is summary `avg_accuracy` over the heldout split (upstream judge_results.py's avg_accuracy, the "
        "paper's pass@1, over the 290 test proofs whose human grades agree), with upstream's per-competition "
        "accuracies beside it; `correct` is upstream's per-reply verdict (extract_judgement == gold_judgement). A "
        "closed solver reproduces it with `upstream_choice` on a reply to `data.upstream_prompt` (temperature 0.8, "
        "16,000 max tokens). Quirk reproduced: an unparsed, empty or declined reply is the verdict `incorrect`. "
        "Interface limits: upstream samples 5 replies per proof and averages them (pass@1); one trial is one reply, "
        "so pass@1 is matched in expectation and maj@5 is not computed. The Naive Baseline's coin is credited at 1/2."
    ),
    preserve_groups=True,
)
