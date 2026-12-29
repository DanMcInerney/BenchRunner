"""LegalBench (IRAC Core): 12 curated Stanford legal reasoning tasks across all 6 IRAC categories.

Upstream: Guha et al., NeurIPS 2023. Evaluator of record: `HazyResearch/legalbench` @ `b46bf4ff`,
`evaluation.py::evaluate`, which sends every task used here (successor_liability included, since it is listed
in `EXACT_MATCH_BALANCED_ACC_TASKS` before its F1 branch is reached) to `evaluate_exact_match_balanced_accuracy`:
the answer and the generation are normalised (punctuation removed, stripped, lower-cased) and scored with
sklearn `balanced_accuracy_score`, i.e. the mean recall over the gold classes present. The repository carries
no code licence, so the rule is re-implemented here, not copied. Data: `nguha/legalbench` on HF at `COMMIT`.

Closed mapping: the chosen option is the generation, so a row is right iff the unique top option is the gold
one; a tie or a missing answer matches no class (upstream's unparseable generation). The key records upstream's
normalised gold label, the class balanced accuracy averages over.

Spans Issue Spotting, Rule Recall, Rule Application, Interpretation, and Rhetorical Understanding
(non-overlapping with `contractnli` and `maud`). Normalizes choices cleanly per task (including
canonical sorted multi-label combinations for `successor_liability`), uses neutral hashed case IDs
to eliminate raw row-order and task-prefix base-rate leaks, groups shared contracts and legislative
bills across splits, and keeps diagnostic `slice` / intermediate rule labels strictly in `aux.jsonl`.
"""

from __future__ import annotations

import ast
import hashlib
import string
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import closed, declarative, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import ProvenanceClass, UpstreamPin

UPSTREAM_COMMIT = "b46bf4ffae90524b2b72aaa30e7745fe9db64481"
COMMIT = "daec8237410aa23e3faf4bc41ad8b3a7e1696826"
"""HF dataset revision of `nguha/legalbench`."""
_BASE_URL = f"https://huggingface.co/datasets/nguha/legalbench/resolve/{COMMIT}/data"


@dataclass(frozen=True)
class _TaskSpec:
    name: str
    irac_category: str
    sha256: str


TASK_SPECS: tuple[_TaskSpec, ...] = (
    _TaskSpec(
        "abercrombie",
        "rule_application",
        "8e2e9051584fa6da66ba14a6a65310b03053af39869a5673ee43a9e378debab8",
    ),
    _TaskSpec(
        "corporate_lobbying",
        "rule_application",
        "10081a4a8e7ccbd731554bd7931552579f3ddc8ef9cc38f2c53cf9cc797790a8",
    ),
    _TaskSpec(
        "hearsay",
        "rule_application",
        "f6ce5ed63ba93768eafa611610312a42a1b4d70ae57addf2e04bf87cf2bd4be9",
    ),
    _TaskSpec(
        "international_citizenship_questions",
        "rule_recall",
        "2aea86c9b0948cb919823aaa13d8e66f8da2cf9a185f56374944b67085104390",
    ),
    _TaskSpec(
        "personal_jurisdiction",
        "rule_application",
        "d3537c25a7de82386acb13eab665743c3b814c0431fa03748cd4b9d476fa2e4c",
    ),
    _TaskSpec(
        "overruling",
        "issue_spotting",
        "49dfa6ee1221f4a810df0334629859d4ad5d44b8f6b182f037b6c83a3e9e8661",
    ),
    _TaskSpec(
        "consumer_contracts_qa",
        "interpretation",
        "c407e5463a98a1d319fbd11c0e31c3598492dbdc41e7d425e0af731968668842",
    ),
    _TaskSpec(
        "diversity_1",
        "rule_application",
        "904fa5852012c1ee40302c269acba0eda0e085890164ced743649e92340996e4",
    ),
    _TaskSpec(
        "successor_liability",
        "issue_spotting",
        "149d2326c66a5b509fec6ca099d2d514b7552f788971216d568d3d37a696568e",
    ),
    _TaskSpec(
        "unfair_tos",
        "interpretation",
        "f737642e3d2f19c5fc0a23dbb8883b6630104ea2ea9a04e75f5e22ad6da37b82",
    ),
    _TaskSpec(
        "proa",
        "interpretation",
        "704f49fe4d9388ebad2a68b2a95ec49da24b5451219767e8ec8cf96c334154b0",
    ),
    _TaskSpec(
        "scalr",
        "rhetorical_understanding",
        "8ae2066c831e2b315745949aa44a932a5d41346089877657daba1afb18bb8086",
    ),
)

SOURCES: tuple[Source, ...] = tuple(
    Source(file=f"{spec.name}/test.tsv", url=f"{_BASE_URL}/{spec.name}/test.tsv", sha256=spec.sha256) for spec in TASK_SPECS
)

_YES_NO: tuple[str, str] = ("Yes", "No")

_ABERCROMBIE_OPTIONS: tuple[str, ...] = (
    "Generic",
    "Descriptive",
    "Suggestive",
    "Arbitrary",
    "Fanciful",
)

_UNFAIR_TOS_OPTIONS: tuple[str, ...] = (
    "Arbitration",
    "Choice of law",
    "Content removal",
    "Contract by using",
    "Jurisdiction",
    "Limitation of liability",
    "Other",
    "Unilateral change",
    "Unilateral termination",
)

_SUCCESSOR_LIABILITY_OPTIONS: tuple[str, ...] = (
    "de facto merger; mere continuation",
    "express agreement",
    "express agreement; implied assumption of liability",
    "fraudulent conveyance; mere continuation",
    "mere continuation",
)


def _hash_hex(text: str, *, digest_size: int = 8) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=digest_size).hexdigest()


def _norm_ws(text: str) -> str:
    return " ".join(text.lower().split())


def _match_option(raw_answer: str, options: Sequence[str]) -> int | None:
    needle = _norm_ws(raw_answer)
    for idx, opt in enumerate(options):
        if _norm_ws(opt) == needle:
            return idx
    return None


def upstream_label(text: str) -> str:
    """`evaluation.py::normalize(text, stem=False)`: drop `string.punctuation`, strip, lower-case."""
    return str(text).translate(str.maketrans("", "", string.punctuation)).strip().lower()


def _normalize_successor_answer(raw_answer: str) -> str:
    """Canonicalize LegalBench `successor_liability` list-string answers into a sorted `'; '`-joined label."""
    text = raw_answer.strip()
    if not text:
        return ""
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        parsed = [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(parsed, str):
        items = [parsed.strip().lower()] if parsed.strip() else []
    elif isinstance(parsed, list | tuple | set):
        items = sorted({" ".join(str(x).strip().lower().split()) for x in parsed if str(x).strip()})
    else:
        items = [" ".join(str(parsed).strip().lower().split())]
    return "; ".join(items)


def _parse_task_row(
    spec: _TaskSpec,
    row: Mapping[str, Any],
) -> tuple[str, str, list[str], int, str, dict[str, Any] | None] | None:
    """Convert one raw LegalBench TSV row into `(evidence, prompt, options, ans_idx, group, aux)`."""
    task = spec.name
    raw_ans = str(row.get("answer") or "").strip()

    if task == "abercrombie":
        evidence = str(row.get("text") or "").strip()
        if not evidence:
            return None
        ans_idx = _match_option(raw_ans, _ABERCROMBIE_OPTIONS)
        if ans_idx is None:
            return None
        prompt = "Under the Abercrombie trademark distinctiveness spectrum, which category best describes this mark?"
        return evidence, prompt, list(_ABERCROMBIE_OPTIONS), ans_idx, f"ab-{_hash_hex(_norm_ws(evidence))}", None

    if task == "corporate_lobbying":
        bill_title = str(row.get("bill_title") or "").strip()
        bill_summary = str(row.get("bill_summary") or "").strip()
        company_name = str(row.get("company_name") or "").strip()
        company_desc = str(row.get("company_description") or "").strip()
        ans_idx = _match_option(raw_ans, _YES_NO)
        if not bill_title or not company_name or ans_idx is None:
            return None
        evidence = (
            f"Company: {company_name}\nCompany Description: {company_desc}\n\nBill Title: {bill_title}\nBill Summary: {bill_summary}"
        ).strip()
        prompt = "Is this congressional bill relevant to the company's business or lobbying interests?"
        # Group by bill so multiple companies evaluated against the same legislative bill stay on one split side.
        group = f"bill-{_hash_hex(_norm_ws(bill_title))}"
        return evidence, prompt, list(_YES_NO), ans_idx, group, None

    if task == "hearsay":
        evidence = str(row.get("text") or "").strip()
        ans_idx = _match_option(raw_ans, _YES_NO)
        if not evidence or ans_idx is None:
            return None
        prompt = "Under the U.S. Federal Rules of Evidence, is the statement or conduct described above hearsay?"
        sl = str(row.get("slice") or "").strip()
        aux = {"slice": sl} if sl else None
        return evidence, prompt, list(_YES_NO), ans_idx, f"hs-{_hash_hex(_norm_ws(evidence))}", aux

    if task == "international_citizenship_questions":
        evidence = str(row.get("question") or "").strip()
        ans_idx = _match_option(raw_ans, _YES_NO)
        if not evidence or ans_idx is None:
            return None
        prompt = "Based on international citizenship law, is the answer to this question Yes or No?"
        return evidence, prompt, list(_YES_NO), ans_idx, f"icq-{_hash_hex(_norm_ws(evidence))}", None

    if task == "personal_jurisdiction":
        evidence = str(row.get("text") or "").strip()
        ans_idx = _match_option(raw_ans, _YES_NO)
        if not evidence or ans_idx is None:
            return None
        prompt = "Does the court have personal jurisdiction over the defendant in the forum where the lawsuit is filed?"
        sl = str(row.get("slice") or "").strip()
        aux = {"slice": sl} if sl else None
        return evidence, prompt, list(_YES_NO), ans_idx, f"pj-{_hash_hex(_norm_ws(evidence))}", aux

    if task == "overruling":
        evidence = str(row.get("text") or "").strip()
        ans_idx = _match_option(raw_ans, _YES_NO)
        if not evidence or ans_idx is None:
            return None
        prompt = "Does this judicial excerpt explicitly overrule a prior legal precedent?"
        return evidence, prompt, list(_YES_NO), ans_idx, f"ovr-{_hash_hex(_norm_ws(evidence))}", None

    if task == "consumer_contracts_qa":
        contract = str(row.get("contract") or "").strip()
        question = str(row.get("question") or "").strip()
        ans_idx = _match_option(raw_ans, _YES_NO)
        if not contract or not question or ans_idx is None:
            return None
        # Group by normalized contract text so no contract leaks across dev/heldout splits.
        group = f"contract-{_hash_hex(_norm_ws(contract))}"
        return contract, question, list(_YES_NO), ans_idx, group, None

    if task == "diversity_1":
        evidence = str(row.get("text") or "").strip()
        ans_idx = _match_option(raw_ans, _YES_NO)
        if not evidence or ans_idx is None:
            return None
        prompt = "Does a federal court have diversity jurisdiction over this lawsuit under 28 U.S.C. § 1332?"
        # Keep intermediate sub-predicate labels strictly in aux.jsonl (never in items.jsonl).
        aux = {
            "parties_are_diverse": str(row.get("parties_are_diverse") or "").strip(),
            "aic_is_met": str(row.get("aic_is_met") or "").strip(),
        }
        return evidence, prompt, list(_YES_NO), ans_idx, f"div-{_hash_hex(_norm_ws(evidence))}", aux

    if task == "successor_liability":
        evidence = str(row.get("text") or "").strip()
        canon_ans = _normalize_successor_answer(raw_ans)
        if not evidence or not canon_ans:
            return None
        options = list(_SUCCESSOR_LIABILITY_OPTIONS)
        if canon_ans not in options:
            options.append(canon_ans)
            options.sort()
        ans_idx = options.index(canon_ans)
        prompt = "Which successor liability exception(s) apply to the asset acquisition described above?"
        return evidence, prompt, options, ans_idx, f"sl-{_hash_hex(_norm_ws(evidence))}", None

    if task == "unfair_tos":
        evidence = str(row.get("text") or "").strip()
        ans_idx = _match_option(raw_ans, _UNFAIR_TOS_OPTIONS)
        if not evidence or ans_idx is None:
            return None
        prompt = (
            "Under EU consumer protection law, which category of potentially unfair Terms of Service clause "
            "does this excerpt belong to (or 'Other' if none)?"
        )
        return evidence, prompt, list(_UNFAIR_TOS_OPTIONS), ans_idx, f"utos-{_hash_hex(_norm_ws(evidence))}", None

    if task == "proa":
        evidence = str(row.get("text") or "").strip()
        ans_idx = _match_option(raw_ans, _YES_NO)
        if not evidence or ans_idx is None:
            return None
        prompt = "Does this statutory provision create an explicit private right of action?"
        return evidence, prompt, list(_YES_NO), ans_idx, f"proa-{_hash_hex(_norm_ws(evidence))}", None

    if task == "scalr":
        evidence = str(row.get("question") or "").strip()
        options = [str(row.get(f"choice_{i}") or "").strip() for i in range(5)]
        if not evidence or any(not opt for opt in options) or not raw_ans.isdigit():
            return None
        ans_idx = int(raw_ans)
        if not (0 <= ans_idx < len(options)):
            return None
        prompt = "Which Supreme Court holding best follows from and applies to the legal passage above?"
        return evidence, prompt, options, ans_idx, f"scalr-{_hash_hex(_norm_ws(evidence))}", None

    return None


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    seen_ids: set[str] = set()
    for spec in TASK_SPECS:
        rows = declarative.read_records(raw, f"{spec.name}/test.tsv", fmt="tsv")
        for idx, row in enumerate(rows):
            parsed = _parse_task_row(spec, row)
            if parsed is None:
                continue
            evidence, prompt, options, ans_idx, group, aux = parsed
            # Neutral hash ID prevents both raw row-order label correlation and task-prefix base-rate leaks.
            id_src = f"{spec.name}\x1f{idx}\x1f{_norm_ws(evidence)}\x1f{_norm_ws(prompt)}"
            base_id = f"lb-{_hash_hex(id_src, digest_size=6)}"
            cid = base_id if base_id not in seen_ids else f"{base_id}-{idx}"
            seen_ids.add(cid)

            aux_payload: dict[str, Any] = {"raw_index": str(row.get("index", idx))}
            if aux:
                aux_payload.update(aux)

            case, key = closed.pair(
                cid,
                evidence,
                [(prompt, options, ans_idx)],
                group=group,
                data={"task": spec.name, "irac_category": spec.irac_category},
                aux=aux_payload,
                band=spec.name,
            )
            # Upstream's class for balanced accuracy is the normalised raw answer (scalr: the choice index;
            # successor_liability: the list string, so annotation order makes distinct classes).
            key["label"] = upstream_label(str(row.get("answer") or ""))
            yield case, key


def _choice(probs: Sequence[float] | None) -> int | None:
    """The generation a closed answer stands for: its unique top option, or none on a tie or no answer."""
    top = closed.top_indices(probs)
    return int(top[0]) if top.size == 1 else None


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """Shared closed metrics, with `correct` = upstream exact match of the chosen option (a tie matches nothing)."""
    metrics, predictions = closed.grade_with_predictions(case, output, answer)
    width = len(case.payload["questions"][0]["options"])
    metrics["correct"] = float(_choice(predictions[0]) == closed.best_index(closed.answers_of(answer)[0], width))
    return metrics


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Per-task balanced accuracy (mean recall over upstream's gold classes) and its mean over the 12 tasks."""
    recalls: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for case in cases:
        metrics = getattr(records.get(case.id), "metrics", None)
        key = answers[case.id]
        if not metrics or "correct" not in metrics or not isinstance(key, Mapping) or "label" not in key:
            continue
        recalls[str(key["band"])][str(key["label"])].append(float(metrics["correct"]))
    out: dict[str, float] = {}
    for task, by_class in recalls.items():
        per_class = [sum(hits) / len(hits) for hits in by_class.values()]
        out[f"{task}_balanced_accuracy"] = sum(per_class) / len(per_class)
    tasks = [out.get(f"{spec.name}_balanced_accuracy") for spec in TASK_SPECS]
    if all(value is not None for value in tasks):
        out["balanced_accuracy"] = sum(value for value in tasks if value is not None) / len(tasks)
    return out


BENCHMARK = declarative.mc_benchmark(
    "legalbench",
    read,
    area="Law and governance",
    mission="Apply U.S. and international legal doctrine carefully to select the single correct option.",
    sources=SOURCES,
    licence="CC-BY-4.0",
    heldout=0.75,
    grade_fn=grade,
    summary=summary,
    scale=score.Scale(floor=None, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo="HazyResearch/legalbench",
        commit=UPSTREAM_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        scorer_symbol="evaluation.py::evaluate_exact_match_balanced_accuracy",
    ),
    scorer_note=(
        "Headline is the summary value `balanced_accuracy`: per task, upstream's exact-match balanced accuracy (mean "
        "recall over the gold classes), averaged over the 12 tasks with equal weight; each task's own value is "
        "`<task>_balanced_accuracy`. The per-case `correct` (top option is gold; a tie scores 0) is pooled accuracy, "
        "dominated by international_citizenship_questions (53% of rows). Departures: upstream prompts a model with "
        "the task's few-shot `base_prompt.txt` and string-matches its free generation; here each row is a closed "
        "question in BenchRunner's wording with the task's label set as options, so no exemplars are shown and "
        "format slips cannot occur. successor_liability's options are the label sets seen in the test data, and "
        "choosing the right set is credited whatever the annotated order, which upstream's string match "
        "distinguishes. The headline needs every task measured; a partial selection reports per-task values only."
    ),
)

__all__ = [
    "BENCHMARK",
    "COMMIT",
    "SOURCES",
    "TASK_SPECS",
    "UPSTREAM_COMMIT",
    "grade",
    "read",
    "summary",
    "upstream_label",
]
