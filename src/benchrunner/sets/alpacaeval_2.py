"""AlpacaEval 2.0: 805 instructions, each output compared with GPT-4 Turbo's by a GPT-4 Turbo annotator.

Upstream of record: `tatsu-lab/alpaca_eval` @ cd543a1 (Apache-2.0), `main.evaluate` with its AlpacaEval 2.0 defaults:
the annotator `weighted_alpaca_eval_gpt4_turbo` (prompt `alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt`,
`gpt-4-1106-preview`, temperature 1, max_tokens 1, top-5 logprobs, `logprob_parser` with numerator "m"), run by
`PairwiseAnnotator.annotate_head2head(outputs_1=reference, outputs_2=model)`, and the metric
`metrics.get_length_controlled_winrate` (GLM `length_controlled_v1`, which also reports `metrics.get_winrate`). Data from
the `tatsu-lab/alpaca_eval` dataset (CC-BY-NC-4.0): the reference outputs `alpaca_eval_gpt4_baseline.json` and the GLM's
`df_gamed.csv` (instruction difficulties and the annotations of two gamed baselines).

- Per instruction the presentation order is fixed by `random.Random("is_switched_outputs" + instruction + "0")`.
- The prompt is filled by `utils.make_prompts` (each placeholder's first occurrence, in turn), stripped and split into
  chat messages by `utils.prompt_to_chatml`, quirks included.
- An output identical to the baseline is a draw (preference 1.5) without asking the judge.
- The preference is 2 - P(m) / (P(m) + P(M)) over the first generated token's top-5 alternatives (an identifier missing
  from them has probability 0), then 3 - x when the order was switched. Neither identifier among them, or a reply of
  more than one token, drops the example (upstream's NaN). A judge endpoint that returns no token logprobs gives
  upstream's weighted annotator nothing to read: that is a setup error for the run.
- `summary` is upstream's leaderboard row: `get_winrate`'s columns, `avg_length`, and `length_controlled_winrate` /
  `lc_standard_error`. The latter fit an L1 logistic regression (scikit-learn `LogisticRegressionCV`, liblinear,
  GroupKFold(5), each preference split into a label-1 and a label-0 row) of the preference on tanh(length difference /
  its std), instruction difficulty and a not-gamed indicator, together with df_gamed's 1610 gamed annotations at weight
  0.1, then average the prediction at length difference 0. Annotation row k (instructions in reference order) takes
  instruction k's difficulty, as upstream's `reset_index` does: the instruction's own only on the full set.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib.metadata
import math
import random
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from scipy.special import logsumexp

from .. import declarative, roles, score
from ..dataset import Case, Source
from ..runner import Record
from ..types import Misconfigured, ModelCompletion, ModelRequest, ModelRole, ProvenanceClass, ScoringError, TokenLogprob, UpstreamPin
from ._scorer_deps import scorer_module

NAME = "alpacaeval_2"
COMMIT = "cd543a149df89434d8a54582c0151c0b945c3d20"
DATASET_COMMIT = "2edc6fad8be6b14ea7230aabfd08188da6b8b814"
GAMED_FILE = "df_gamed.csv"
SOURCES: tuple[Source, ...] = (
    Source(
        file="alpaca_eval_gpt4_baseline.json",
        url=f"https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/{DATASET_COMMIT}/alpaca_eval_gpt4_baseline.json",
        sha256="83db546b872ddebee8965fd05fa48461ee3c32bc695c62fb57f2d214ff741ec4",
    ),
    # metrics/glm_winrate.py::_get_featurized_data downloads it from the dataset's head, which is this revision.
    Source(
        file=GAMED_FILE,
        url=f"https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/{DATASET_COMMIT}/{GAMED_FILE}",
        sha256="97aeec3f1c7de6dee6fd31fe66f1702623f4614c3efe1c6fc5f4927cd5fd674d",
    ),
)
GAMED_COLUMNS = ["preference", "index", "std_delta_len", "instruction_difficulty", "not_gamed_baseline", "model"]

# evaluators_configs/weighted_alpaca_eval_gpt4_turbo/configs.yaml (top_p is not sent: upstream sends the API default 1)
OFFICIAL_JUDGE = "gpt-4-1106-preview"
BASELINE_MODEL = "gpt4_1106_preview"
JUDGE_TEMPERATURE = 1.0
JUDGE_MAX_TOKENS = 1
TOP_LOGPROBS = 5
NUMERATOR_TOKEN = "m"
DENOMINATOR_TOKENS = ("m", "M")
# metrics/glm_winrate.py: GLM_INFO["length_controlled_v1"] and fit_LogisticRegressionCV's defaults.
LC_REGULARIZE_TO_BASELINE_LAMBDA = 0.2
LC_N_SPLITS = 5
LC_RANDOM_STATE = 123
# The scikit-learn release the differential vectors ran upstream's code with; 1.10 removed `penalty` and `dual`.
SKLEARN_TESTED = "1.7.2"
# PairwiseAnnotator(seed=0) -> RandomSwitchTwoColumnsProcessor(_switch_column="is_switched_outputs", seed=0).
SWITCH_SEED_PREFIX = "is_switched_outputs"
SEED = 0
_CHAT_ROLES = ("system", "user", "assistant")

# evaluators_configs/alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt, verbatim (no trailing newline).
PROMPT_TEMPLATE = (
    '<|im_start|>system\n'
    'You are a highly efficient assistant, who evaluates and selects the best large language model (LLMs) based on the quality of their responses to a given instruction. This process will be used to create a leaderboard reflecting the most accurate and human-preferred answers.\n'
    '<|im_end|>\n'
    '<|im_start|>user\n'
    "I require a leaderboard for various large language models. I'll provide you with prompts given to these models and their corresponding outputs. Your task is to assess these responses, and select the model that produces the best output from a human perspective.\n"
    '\n'
    '## Instruction\n'
    '\n'
    '{\n'
    '    "instruction": """{instruction}""",\n'
    '}\n'
    '\n'
    '## Model Outputs\n'
    '\n'
    'Here are the unordered outputs from the models. Each output is associated with a specific model, identified by a unique model identifier.\n'
    '\n'
    '{\n'
    '    {\n'
    '        "model_identifier": "m",\n'
    '        "output": """{output_1}"""\n'
    '    },\n'
    '    {\n'
    '        "model_identifier": "M",\n'
    '        "output": """{output_2}"""\n'
    '    }\n'
    '}\n'
    '\n'
    '## Task\n'
    '\n'
    'Evaluate the models based on the quality and relevance of their outputs, and select the model that generated the best output. Answer by providing the model identifier of the best model. We will use your output as the name of the best model, so make sure your output only contains one of the following model identifiers and nothing else (no quotes, no spaces, no new lines, ...): m or M.\n'
    '\n'
    '## Best Model Identifier\n'
    '<|im_end|>'
)


def _response_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        for key in ("text", "output"):
            if key in output and output[key] is not None:
                return str(output[key])
        return ""
    return str(output)


def read_gamed(raw: Path) -> dict[int, dict[str, Any]]:
    """`df_gamed.csv` by instruction index: `{"instruction_difficulty": d, "gamed": [[row, preference, std_delta_len], ...]}`.

    Upstream reads difficulty as `df_gamed.drop_duplicates("index")["instruction_difficulty"][g]`, by row label; the
    file must list instruction g's first row at row g, so that label is the instruction index.
    """
    by_index: dict[int, dict[str, Any]] = {}
    with open(raw / GAMED_FILE, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        if next(reader) != GAMED_COLUMNS:
            raise ValueError(f"{NAME}: {GAMED_FILE} must have the columns {GAMED_COLUMNS}")
        for row, (preference, index, std_delta_len, difficulty, not_gamed, _model) in enumerate(reader):
            idx = int(index)
            if not_gamed != "False":
                raise ValueError(f"{NAME}: {GAMED_FILE} row {row} is not a gamed-baseline annotation")
            entry = by_index.get(idx)
            if entry is None:
                if row != idx:
                    raise ValueError(f"{NAME}: {GAMED_FILE} lists instruction {idx} first at row {row}, not {idx}")
                entry = by_index[idx] = {"instruction_difficulty": float(difficulty), "gamed": []}
            elif float(difficulty) != entry["instruction_difficulty"]:
                raise ValueError(f"{NAME}: {GAMED_FILE} gives instruction {idx} two difficulties")
            entry["gamed"].append([row, float(preference), float(std_delta_len)])
    return by_index


def read(raw: Path) -> Iterator[declarative.QAItem]:
    rows = declarative.read_records(raw, "alpaca_eval_gpt4_baseline.json", fmt="json")
    gamed = read_gamed(raw)
    if set(gamed) != set(range(len(rows))):
        raise ValueError(f"{NAME}: {GAMED_FILE} must cover exactly the {len(rows)} instructions of the reference outputs")
    for idx, row in enumerate(rows):
        instruction = str(row["instruction"])
        baseline_output = str(row["output"])
        source_dataset = str(row.get("dataset") or "unknown").strip() or "unknown"
        baseline_model = str(row.get("generator") or BASELINE_MODEL).strip() or BASELINE_MODEL
        cid = f"alpacaeval2-{idx:04d}"
        group = "q-" + hashlib.blake2b(" ".join(instruction.lower().split()).encode("utf-8"), digest_size=8).hexdigest()
        yield declarative.QAItem(
            id=cid,
            # The solver sees the instruction as upstream's chat-model generation sends it (prompt_to_chatml strips).
            prompt=instruction.strip(),
            # `index` orders annotations as upstream's merge onto the reference outputs does; `glm` is this
            # instruction's share of df_gamed.csv, which `summary` reassembles from the whole key.
            answer={
                "instruction": instruction,
                "reference": baseline_output,
                "baseline_model": baseline_model,
                "band": source_dataset,
                "index": idx,
                "glm": gamed[idx],
            },
            group=group,
            band=source_dataset,
            data={"source_dataset": source_dataset},
            aux={"baseline_model": baseline_model, "baseline_chars": len(baseline_output)},
        )


def is_switched(instruction: str) -> bool:
    """`RandomSwitchTwoColumnsProcessor.preprocess`: whether the model's output is shown first (as "m")."""
    return random.Random(SWITCH_SEED_PREFIX + instruction + str(SEED)).choices([False, True], k=1)[0]


def make_prompt(instruction: str, output_1: str, output_2: str) -> str:
    """`utils.make_prompts` (batch_size 1): replace each placeholder's first occurrence, in template order."""
    prompt = PROMPT_TEMPLATE
    for key, value in (("instruction", instruction), ("output_1", output_1), ("output_2", output_2)):
        prompt = prompt.replace("{" + key + "}", value, 1)
    return prompt


def _string_to_dict(to_convert: str) -> dict[str, str]:
    return {s.split("=", 1)[0]: s.split("=", 1)[1] for s in to_convert.split(" ") if len(s) > 0}


def prompt_to_chatml(prompt: str, start_token: str = "<|im_start|>", end_token: str = "<|im_end|>") -> list[dict[str, str]]:
    """`utils.prompt_to_chatml` after `openai_completions` strips the prompt; an input that crashes it is unmeasured."""
    prompt = prompt.strip()
    if not (prompt.startswith(start_token) and prompt.endswith(end_token)):
        raise ScoringError("alpacaeval_2: the filled prompt breaks upstream's ChatML assertion")
    messages: list[dict[str, str]] = []
    try:
        for part in prompt.split(start_token)[1:]:
            newline_splitted = part.split("\n", 1)
            role = newline_splitted[0].strip()
            content = newline_splitted[1].split(end_token, 1)[0].strip()
            other_params = _string_to_dict(role.split("system", 1)[-1]) if role.startswith("system") and role != "system" else {}
            if role.startswith("system"):
                role = "system"
            messages.append(dict(content=content, role=role, **other_params))
    except IndexError as exc:
        raise ScoringError(f"alpacaeval_2: an output's ChatML markers crash upstream's prompt_to_chatml: {exc}") from exc
    if any(m["role"] not in _CHAT_ROLES for m in messages):
        raise ScoringError("alpacaeval_2: an output's ChatML markers make a message role the judge API rejects")
    return messages


def judge_messages(instruction: str, baseline: str, candidate: str) -> list[dict[str, str]]:
    """The annotator's request for one instruction: baseline is output_1, the model output_2, then switched or not."""
    output_1, output_2 = (candidate, baseline) if is_switched(instruction) else (baseline, candidate)
    return prompt_to_chatml(make_prompt(instruction, output_1, output_2).strip())


def preference_from_top(top: Mapping[str, float], switched: bool) -> float | None:
    """`logprob_parser(numerator_token="m", denominator_tokens=["m", "M"], is_binarize=False)` on one token's top
    alternatives, then `RandomSwitchTwoColumnsProcessor.postprocess` (3 - x when switched).

    An identifier missing from the alternatives has log-probability -inf; with neither present upstream's preference
    is NaN and the example is dropped (None here).
    """
    found = {token: logprob for token, logprob in top.items() if token in DENOMINATOR_TOKENS}
    if not found:
        return None
    numerator = found.get(NUMERATOR_TOKEN, -math.inf)
    denominator = logsumexp([found.get(token, -math.inf) for token in DENOMINATOR_TOKENS])
    preference = 2.0 - float(np.exp(numerator - denominator))
    return 3.0 - preference if switched else preference


def grade(case: Case, output: Mapping[str, Any] | None, answer: Any) -> dict[str, float]:
    """One AlpacaEval 2.0 annotation; `win_rate` is 100 x (preference - 1), so its mean is `get_winrate`'s.

    `length` (the output's characters) feeds `summary`'s length control and `avg_length`.
    """
    instruction, baseline = answer["instruction"], answer["reference"]
    candidate = _response_text(output)
    if candidate == baseline:  # PairwiseAnnotatorLocal._preprocess: identical outputs are a draw, never judged
        preference = 1.5
    else:
        messages = judge_messages(instruction, baseline, candidate)
        reply = roles.judge_for_role("judge").ask(
            messages, temperature=JUDGE_TEMPERATURE, max_tokens=JUDGE_MAX_TOKENS, top_logprobs=TOP_LOGPROBS
        )
        if not reply.logprobs or not any(lp.top for lp in reply.logprobs):
            raise Misconfigured(
                f"{NAME}: the bound judge returned no top-{TOP_LOGPROBS} token logprobs; upstream's weighted annotator "
                "(logprob_parser) reads its preference from them, so bind a judge endpoint that returns logprobs"
            )
        if len(reply.logprobs) != 1:  # logprob_parser parses every token; _parse_completions drops a batch of != 1
            raise ScoringError(f"{NAME}: the judge returned {len(reply.logprobs)} tokens for max_tokens=1 (upstream drops the example)")
        found = preference_from_top(reply.logprobs[0].top, is_switched(instruction))
        if found is None:
            raise ScoringError(f"{NAME}: neither m nor M among the judge's top-{TOP_LOGPROBS} tokens (upstream drops the example)")
        preference = found
    return {"win_rate": (preference - 1.0) * 100.0, "preference": preference, "length": float(len(candidate))}


def get_winrate(preferences: Sequence[float]) -> dict[str, float]:
    """`metrics.get_winrate`: `AbsoluteScoringRule` and `ZeroOneScoringRule` over the annotated preferences."""
    n = len(preferences)
    shifted = [p - 1.0 for p in preferences]
    mean = sum(shifted) / n
    out = {
        "win_rate": mean * 100.0,
        "n_wins": float(sum(p > 0.5 for p in shifted)),
        "n_wins_base": float(sum(p < 0.5 for p in shifted)),
        "n_draws": float(sum(p == 1.5 for p in preferences)),
        "n_total": float(n),
    }
    if n > 1:  # pandas `sem` (ddof=1) is NaN for a single value
        out["standard_error"] = (sum((x - mean) ** 2 for x in shifted) / (n - 1)) ** 0.5 / n**0.5 * 100.0
    # ZeroOneScoringRule: 1.5 is kept as a draw, every other preference is rounded half to even.
    discrete = [1.5 if p == 1.5 else float(round(p)) for p in preferences]
    out["discrete_win_rate"] = (sum(discrete) / n - 1.0) * 100.0
    return out


@dataclasses.dataclass(frozen=True)
class GlmTable:
    """df_gamed.csv as the GLM uses it: difficulty by instruction index, and the gamed rows in file order."""

    difficulty: Mapping[int, float]
    gamed: np.ndarray
    """One row per df_gamed.csv row: preference, std_delta_len, instruction_difficulty."""


def glm_table(answers: Mapping[str, Any]) -> GlmTable:
    """Reassemble df_gamed.csv from the key, where each instruction's answer carries its difficulty and gamed rows."""
    difficulty: dict[int, float] = {}
    rows: dict[int, tuple[float, float, float]] = {}
    for answer in answers.values():
        glm = answer.get("glm") if isinstance(answer, Mapping) else None
        if glm is None:
            raise Misconfigured(f"{NAME}: the key predates the pinned {GAMED_FILE}; re-run `benchrunner ingest {NAME} --fetch`")
        d = float(glm["instruction_difficulty"])
        difficulty[int(answer["index"])] = d
        for row, preference, std_delta_len in glm["gamed"]:
            rows[int(row)] = (float(preference), float(std_delta_len), d)
    if sorted(rows) != list(range(len(rows))):
        raise ValueError(f"{NAME}: the answers hold an incomplete {GAMED_FILE}; pass the whole key")
    return GlmTable(difficulty=difficulty, gamed=np.array([rows[i] for i in range(len(rows))], dtype=float).reshape(-1, 3))


def _sklearn() -> ModuleType:
    sklearn = scorer_module("sklearn", benchmark=NAME, package="scikit-learn")
    major, minor = (int(part) for part in re.match(r"(\d+)\.(\d+)", sklearn.__version__).groups())  # type: ignore[union-attr]
    if (major, minor) >= (1, 10):
        raise Misconfigured(
            f"{NAME}: upstream's fit_LogisticRegressionCV passes penalty= and dual=, which scikit-learn "
            f"{sklearn.__version__} no longer accepts; install scikit-learn=={SKLEARN_TESTED}"
        )
    return sklearn


def check_ready() -> None:
    """Plan-time probe: the length-controlled win rate runs upstream's scikit-learn fit."""
    _sklearn()


def _logloss_continuous(y_true: Any, y_pred: Any, true_prob: Any, true_sample_weight: Any = None) -> float:
    """`metrics/glm_winrate.py::logloss_continuous` with `logloss` (Apache-2.0, alpaca_eval @ cd543a1), transcribed."""
    y_true = np.where(y_true == 1, true_prob, 1 - true_prob)
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    all_logloss = y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
    if true_sample_weight is not None:
        all_logloss = all_logloss * true_sample_weight
    return -np.mean(all_logloss)


def _fit_logistic_regression_cv(features: np.ndarray, prob: np.ndarray, sample_weight: np.ndarray) -> Any:
    """`fit_LogisticRegressionCV(data, "preference", is_ytrue_proba=True, sample_weight=..., n_splits=5)`.

    Every row appears twice, labelled 1 with weight p and 0 with weight 1 - p (times its sample weight), both copies in
    one group of a GroupKFold; the CV score is upstream's continuous log loss.
    """
    sklearn = _sklearn()
    linear_model = scorer_module("sklearn.linear_model", benchmark=NAME, package="scikit-learn")
    metrics = scorer_module("sklearn.metrics", benchmark=NAME, package="scikit-learn")
    model_selection = scorer_module("sklearn.model_selection", benchmark=NAME, package="scikit-learn")
    n = len(prob)
    true_prob = np.concatenate([prob, 1 - prob])
    true_sample_weight = np.concatenate([sample_weight, sample_weight])
    # Upstream sets enable_metadata_routing globally; the context scopes it to this fit.
    with sklearn.config_context(enable_metadata_routing=True):
        scorer = metrics.make_scorer(_logloss_continuous, response_method="predict_proba", greater_is_better=False)
        scorer = scorer.set_score_request(true_sample_weight=True, true_prob=True)
        model = linear_model.LogisticRegressionCV(
            cv=model_selection.GroupKFold(n_splits=LC_N_SPLITS),
            scoring=scorer,
            random_state=LC_RANDOM_STATE,
            dual=False,
            penalty="l1",
            solver="liblinear",
            n_jobs=None,
            fit_intercept=False,
        )
        model.set_fit_request(sample_weight=True)
        model.fit(
            np.concatenate([features, features]),
            np.concatenate([np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64)]),
            sample_weight=true_prob * true_sample_weight,
            groups=np.concatenate([np.arange(n), np.arange(n)]),
            true_sample_weight=true_sample_weight,
            true_prob=true_prob,
        )
    return model


def length_controlled_winrate(preferences: Sequence[float], delta_len: Sequence[float], table: GlmTable) -> dict[str, float]:
    """`get_length_controlled_winrate` (GLM `length_controlled_v1`) for annotations in reference order.

    `delta_len[k]` is len(baseline) - len(output). Features, as upstream's patsy formula
    `np.tanh(std_delta_len) + instruction_difficulty + not_gamed_baseline.astype(float) - 1` builds them:
    tanh(delta / std(delta, ddof=1)), the difficulty upstream looks up for row k (instruction k's), and 1. The gamed rows
    join with feature 0 and sample weight 0.2 / 2. Empty where upstream raises: a NaN feature (one annotation, or every
    delta 0) makes patsy drop the row and the label-aligned preference assignment fail; a row past the difficulty table
    is a KeyError.
    """
    k = len(preferences)
    delta = np.asarray(delta_len, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        std_delta_len = delta / (delta.std(ddof=1) if k > 1 else math.nan)
    if np.isnan(std_delta_len).any() or any(row not in table.difficulty for row in range(k)):
        return {}
    difficulty = np.array([table.difficulty[row] for row in range(k)], dtype=float)
    preference = np.asarray(preferences, dtype=float)
    gamed = table.gamed
    features = np.vstack(
        [
            np.column_stack([np.tanh(gamed[:, 1]), gamed[:, 2], np.zeros(len(gamed))]),
            np.column_stack([np.tanh(std_delta_len), difficulty, np.ones(k)]),
        ]
    )
    prob = np.concatenate([gamed[:, 0], np.where(preference == 0.0, 1.5, preference) - 1])
    sample_weight = np.concatenate([np.full(len(gamed), LC_REGULARIZE_TO_BASELINE_LAMBDA / 2), np.ones(k)])
    keep = ~np.isnan(prob)
    model = _fit_logistic_regression_cv(features[keep], prob[keep], sample_weight[keep])
    predicted = model.predict_proba(np.column_stack([np.zeros(k), difficulty, np.ones(k)]))[:, 1]
    return {
        "length_controlled_winrate": float(predicted.mean() * 100),
        "lc_standard_error": float(predicted.std(ddof=1) / np.sqrt(k) * 100),
    }


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """`main.evaluate`'s leaderboard row for the model: `get_length_controlled_winrate` and `avg_length`.

    Annotations are ordered as upstream's merge onto the reference outputs orders them (instruction index).
    """
    graded = sorted(
        ((answers[c.id]["index"], c.id, m) for c in cases if isinstance(m := getattr(records.get(c.id), "metrics", None), Mapping) and "preference" in m),
        key=lambda item: item[0],
    )
    if not graded:
        return {}
    preferences = [float(m["preference"]) for _, _, m in graded]
    lengths = [float(m["length"]) for _, _, m in graded]
    out = get_winrate(preferences)
    out["avg_length"] = float(int(sum(lengths) / len(lengths)))
    delta_len = [len(answers[cid]["reference"]) - length for (_, cid, _), length in zip(graded, lengths, strict=True)]
    out.update(length_controlled_winrate(preferences, delta_len, glm_table(answers)))
    return out


def conformance_reply(request: ModelRequest) -> ModelCompletion:
    """Offline `verify` judge answering as upstream's annotator reads it: one token whose top alternatives name only the
    longer output's identifier (log-probability 0), so the preference is exactly 1 or 2.

    The gold arm repeats the baseline (a draw that is never judged); the empty floor arm loses.
    """
    content = str(next(m["content"] for m in request.messages if m.get("role") == "user"))
    m_part, big_m_part = content.split('"model_identifier": "M"', 1)
    out_m = m_part.rsplit('"output": """', 1)[1].rsplit('"""', 1)[0]
    out_big_m = big_m_part.split('"output": """', 1)[1].rsplit('"""\n    }\n}', 1)[0]
    token = "m" if len(out_m.strip()) >= len(out_big_m.strip()) else "M"
    top = {token: 0.0, "Both": -31.0, "The": -33.5}
    return ModelCompletion(text=token, logprobs=(TokenLogprob(token=token, logprob=0.0, top=top),))


SCORER_NOTE = (
    "alpacaeval_2: headline is the summary `length_controlled_winrate` (AlpacaEval 2.0's leaderboard headline, from "
    "get_length_controlled_winrate); the summary also carries lc_standard_error, get_winrate's win_rate, "
    "standard_error, n_wins, n_wins_base, n_draws, n_total and discrete_win_rate, and avg_length; the per-item metric "
    "win_rate is 100 x (preference - 1), whose mean is get_winrate's win_rate. Departures: the summary sees only "
    "measured annotations, so an instruction whose annotation upstream drops (neither m nor M among the top 5, NaN "
    "preference) or whose trial ended unmeasured is left out of the length std, the row positions, the prediction "
    "average and avg_length, where upstream keeps a dropped annotation's row in all four and requires an output for every "
    "instruction; a judge endpoint that returns no token logprobs is a setup error for the run (Misconfigured), where "
    "upstream's parser fails on each example and drops it; top_p=1 (the API default) is not sent; patsy's design matrix "
    "is built directly (same columns); scikit-learn must be below 1.10 (vectors produced with "
    f"{SKLEARN_TESTED}; version in grading_revision); where upstream's length-controlled fit raises (fewer than two "
    "annotations, or every length difference 0) the two length-controlled columns are absent; a trial with no output is "
    "judged as an empty answer; an output whose ChatML markers crash upstream's prompt_to_chatml or yield a role the API "
    "rejects is unmeasured."
)


def _dist_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


GRADING_REVISION = f"scikit-learn=={_dist_version('scikit-learn')}"

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        NAME,
        read,
        grader=grade,
        metric="win_rate",
        area="Expression and craft",
        mission="Follow the user's open-ended instruction accurately, clearly, and concisely without unnecessary verbosity.",
        sources=SOURCES,
        licence="CC-BY-NC-4.0",
        heldout=0.5,
        summary=summary,
        roles=(ModelRole(name="judge", grading=True, official_model=OFFICIAL_JUDGE),),
        scale=score.Scale(floor=0.0, ceiling=100.0, domain=(0.0, 100.0), exact_ceiling=False),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.USER_JUDGE,
            repo="tatsu-lab/alpaca_eval",
            commit=COMMIT,
            dataset_revision=DATASET_COMMIT,
            reviewed_at=COMMIT,
            official_judge=OFFICIAL_JUDGE,
            scorer_symbol="src/alpaca_eval/main.py::evaluate",
        ),
    ),
    scorer_note=SCORER_NOTE,
    conformance_replies={"judge": conformance_reply},
    check_ready=check_ready,
    grading_revision=GRADING_REVISION,
)

__all__ = [
    "BASELINE_MODEL",
    "BENCHMARK",
    "COMMIT",
    "DATASET_COMMIT",
    "GAMED_FILE",
    "JUDGE_MAX_TOKENS",
    "JUDGE_TEMPERATURE",
    "OFFICIAL_JUDGE",
    "PROMPT_TEMPLATE",
    "SKLEARN_TESTED",
    "SOURCES",
    "TOP_LOGPROBS",
    "GlmTable",
    "check_ready",
    "conformance_reply",
    "get_winrate",
    "glm_table",
    "grade",
    "is_switched",
    "judge_messages",
    "length_controlled_winrate",
    "make_prompt",
    "preference_from_top",
    "prompt_to_chatml",
    "read",
    "read_gamed",
    "summary",
]
