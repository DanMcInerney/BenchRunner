"""BIG-Bench Hard (BBH): all 27 subtasks, 3-shot chain-of-thought, scored as lm-evaluation-harness `bbh_cot_fewshot`.

Data: Suzgun et al. 2022 (`SaylorTwift/bbh`, MIT), 6,511 items across 27 subtasks, split 50/50 into
`dev` and `heldout`.

Upstream of record: EleutherAI/lm-evaluation-harness @ 9da15d3c8b63e9558c30623c84eded26d27d6fb2 (MIT),
task group `bbh_cot_fewshot` (`lm_eval/tasks/bbh/cot_fewshot/`). The BIG-Bench-Hard repository
(suzgunmirac/BIG-Bench-Hard) ships the data, the CoT prompts and Codex outputs but no evaluator, so
the reproducible evaluator for its generative CoT protocol is lm-eval's, which reads the same
`SaylorTwift/bbh` data and the same 3 CoT exemplars per subtask. Transcribed from it:

- Prompt (`<subtask>.yaml` + `_cot_fewshot_template_yaml`, rendered by `ConfigurableTask.fewshot_context`):
  the subtask description, the 3 exemplars as `Q: {input}\\nA: Let's think step by step.\\n{target}`
  joined by a blank line, then `Q: {input}\\nA: Let's think step by step.\\n`. The YAML files are fetched
  pinned at ingest and rendered here; every rendered prompt equals lm-eval's own rendering.
- Termination (`generation_kwargs.until`, applied by every backend through
  `lm_eval/models/utils.py::postprocess_generated_text`): the response is cut at the first `</s>`, `Q`
  or blank line. Truncating afterwards gives the same text a stopped generation would. Quirk kept: an
  answer `(Q)` is cut too, so the 7 items whose target is `(Q)` can never score.
- Extraction (`filter_list` "get-answer": `lm_eval/filters/extraction.py::RegexFilter` + `take_first`):
  the first match of `(?<=the answer is )(.*)(?=.)`, stripped, else `[invalid]`.
- Verdict (`lm_eval/api/metrics.py::exact_match_hf_evaluate`, no flags): exact string equality with the
  target, compared as numpy strings.
- Headline: group `exact_match`, `weight_by_size: true`, i.e. the plain mean of `exact` over items.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml

from .. import declarative, score
from ..dataset import Case, Source, public_content
from ..types import FunctionSolver, ProvenanceClass, Solver, SolveResult, UpstreamPin

COMMIT = "b5306be6f827cfafbb545ff5a51f96916029b0fd"
LMEVAL_COMMIT = "9da15d3c8b63e9558c30623c84eded26d27d6fb2"
SCORER_SYMBOL = "lm_eval/api/metrics.py::exact_match_hf_evaluate"

SUBTASK_SHA256: tuple[tuple[str, str], ...] = (
    ("boolean_expressions", "201c5687b477440b4514781d0ed3d7ac5bd1d1da83032dc8f46abe3b7372fba3"),
    ("causal_judgement", "8303a4e7ca108d20b4f851d8cbb1928cf3f681e9cf64500be42cf0bd7f6d403a"),
    ("date_understanding", "13057dab7d002972cbea5f93e129fa72c29874c8444f6f788b1aa8c717f501a5"),
    ("disambiguation_qa", "f41c3fb41f2ebd2b1fa78c230764ccd3ce707c0fb6051968ffc8ab989843a127"),
    ("dyck_languages", "e905b7b9b2bf1bf7d58cd16aecf86c7666e95100dd26fca84a8cba5a961db25a"),
    ("formal_fallacies", "61f2b73330e09b70734811d0361eebc430bfd540cecf4e77c571dacc52d46c3d"),
    ("geometric_shapes", "144806462cd985593366d435d47371ac967b9764fd9c0cbc58edb36bbcd89463"),
    ("hyperbaton", "71353c3b0f4a196ae5ce194e2d65601f00c4e8ca49356f8f4368d1edda81ca22"),
    ("logical_deduction_five_objects", "78a5519d4249f2c06d406539b4fe0466d414cc0d83ce39d24411579677296474"),
    ("logical_deduction_seven_objects", "8a008fb7f377e8ab032d1e54707dd02729759877cd1e61373bd8632faf5a004b"),
    ("logical_deduction_three_objects", "7df536d0a2e7ec07bbd6f8944f2cb5913a94355a88a702bd13abb9f45aa20edf"),
    ("movie_recommendation", "1dbff986f03b30934a2408a44fb619a45dbf7b3419b5718bb185ee503d1c9736"),
    ("multistep_arithmetic_two", "23fac824a51eca30a0a261ae521b944b6b13828c34da6ac0d10e58ecdea9d0fe"),
    ("navigate", "fb8bae37cae108bfb02b54b74cd8d70f78347a97f51446fe3b9de14f7045a8fc"),
    ("object_counting", "4a7079a593d4001c7a5123a9a465862c41b81dfbdabdc5d77728d0d8e847e238"),
    ("penguins_in_a_table", "d5429dd894a26109a7162264b857328b23c2ea859ccaab040cb1657c7121e74c"),
    ("reasoning_about_colored_objects", "c2e490bac1a33d408c83ca69caddcf728d15c762937b19de01f9cb107b770497"),
    ("ruin_names", "ba14572899bbea239b5a5e29c22fb4bdf3460a37fdb8e3d24676b8398eef8900"),
    ("salient_translation_error_detection", "1141db583ffd0ec807f9f467da4f4fc877c0a5a1549aea87c9f554a2f9772c5b"),
    ("snarks", "c50521aa4a0aa005d88cfd151e1d5fe16d4244c394c480575aa3799b96907a64"),
    ("sports_understanding", "6c68c3dd782e231475ef4826283ffae80ce778de7d238a5d0ebd518184d65b8d"),
    ("temporal_sequences", "45eb94a2fd58fae89b2f2265b6a726bc8bea06df96e178c2d9c33cac697a0027"),
    ("tracking_shuffled_objects_five_objects", "e3af3fa713cd1f44d19eab952c9ed358aec4535d0b47a1d64c206c70698e35a1"),
    ("tracking_shuffled_objects_seven_objects", "92c0594b9f8b504bd64aa27c2ebf14d340bb69038bec12ed4c82d02ba27c3fae"),
    ("tracking_shuffled_objects_three_objects", "4b652fd0759797c9cdb38ed7ce7422bf360a6f64c2391db9c91b8e9e16900e34"),
    ("web_of_lies", "68feb3608d89adc4549f148edee776d4a0857231c97854551c1b4f77b6390462"),
    ("word_sorting", "e2fff1ec4859fcec49d46b901afa05423dff552df3beef83d21b6d3daea11978"),
)

# lm-eval's `lm_eval/tasks/bbh/cot_fewshot/<subtask>.yaml` at LMEVAL_COMMIT: description + 3 CoT exemplars.
FEWSHOT_SHA256: tuple[tuple[str, str], ...] = (
    ("boolean_expressions", "1ceccc1bb945a46b0cd39156a26b7dc6072a633b6f2211ad683ce7d9ca903b28"),
    ("causal_judgement", "9bd62def1fd3b39a88b064dbcde09457e24f278d5fb863408e3c4006dff905e9"),
    ("date_understanding", "979febf4631cb9184ec5b54925f93f0d16462b19f1b7cc8a6ddce7e3328d194f"),
    ("disambiguation_qa", "0b81fc2f6db03e5be824696573bb2e00dc3076f01cc8eb7db9fc4d5df0cd1596"),
    ("dyck_languages", "adbfb23e90b17bb61429635caf3463b831ec9004b383d4588ec9c88c2f000d76"),
    ("formal_fallacies", "8cba79341ad674c979b56d0f4c78f3b9beec6112efdb6a9239bdf12779e311b6"),
    ("geometric_shapes", "7712619d4dadd7565ef4b2a0a5bf6b6ccf6bd1e05ac9346139bb2af4461e8843"),
    ("hyperbaton", "20be96a3093bdd33ea5bbe46b283c0ec6dd9fa4c3c7932487fa08f7438825386"),
    ("logical_deduction_five_objects", "c48bc9940ad8966c9a6585581b9d4cf16852b8e5b2110750c3dc62c8fb44d448"),
    ("logical_deduction_seven_objects", "ee5d7823a4cb8a5694f6e635c7ce26c9dd94a085330daba26732db7e5fa9610a"),
    ("logical_deduction_three_objects", "5bbd1a003ee2ecd73d90c1bf21066c70f1b027925bdab6bea4520b953ccdb0db"),
    ("movie_recommendation", "33fc4842abc0991b0e7dcfb8528c18526182bcaf9f7611ef1a230cb75b2337de"),
    ("multistep_arithmetic_two", "04bd7aa2f0e56033308a41537e8d6d3460ed334b0bfdb5e2a9a940418facefcc"),
    ("navigate", "6f26fa1a15b8813288aba1a0e734ed501ca175652a2d3176a4457109a33c2a55"),
    ("object_counting", "53077d168136b4f689589bc788964dc85b10eac5e142dea47792d50115be9073"),
    ("penguins_in_a_table", "fe2f8a6ce068b1ef26efda4ce15f2bb63ffd3e2a0dc0804dd992cc5e98352518"),
    ("reasoning_about_colored_objects", "bfa3f8db6284e981de914308d103374587f4bdc37e020e5ed30bb7997a29b60c"),
    ("ruin_names", "4fb2abff2b22fe45dc2c5935f277e07c88c3d5f39a215c23dc8872bc2fa68dc0"),
    ("salient_translation_error_detection", "7075c33fb5c4ee6da0e420bdfa04e3aa71ecc40ec9cddcb8eff69f7cf7849214"),
    ("snarks", "3fb4431116986ee6eadc82391ca77f49ead6ef778c542c67c686e2bb736d304d"),
    ("sports_understanding", "837ad8b6420a8dc17395fb3ab74ac284854498decb52bd50cdc0861e96a1a634"),
    ("temporal_sequences", "62dc017392044176ddd491d0f31b89dcce654f0140d16a818cbe291be398b6e5"),
    ("tracking_shuffled_objects_five_objects", "794985899041ae5fef14588699b889ab0ef2947e7f3e1feed012e8e6a0e288e5"),
    ("tracking_shuffled_objects_seven_objects", "c8170337f92b237da2a8d5b2e5d70571df14dfe8f5ea727fe5206e065bb5bd91"),
    ("tracking_shuffled_objects_three_objects", "7ae6c59b6ba68bc606ae1d15cba4d6f41d90c5152ddb8b44321a613344fd9857"),
    ("web_of_lies", "53cdd1a4cf7979e08a56bc8e37b6e1d6340e1302baba2344f2b6d3da0d8c7c18"),
    ("word_sorting", "5f8af1e2cfe2a7bb831b045228929c4ef32b5885c8cccf28b1f77b9b131725ba"),
)

SOURCES = tuple(
    Source(
        file=f"{subtask}.parquet",
        url=f"https://huggingface.co/datasets/SaylorTwift/bbh/resolve/{COMMIT}/{subtask}/test-00000-of-00001.parquet",
        sha256=digest,
    )
    for subtask, digest in SUBTASK_SHA256
) + tuple(
    Source(
        file=f"cot_fewshot_{subtask}.yaml",
        url=f"https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/{LMEVAL_COMMIT}/lm_eval/tasks/bbh/cot_fewshot/{subtask}.yaml",
        sha256=digest,
    )
    for subtask, digest in FEWSHOT_SHA256
)

# `doc_to_text` of every cot_fewshot task; `_cot_fewshot_template_yaml` sets `target_delimiter: ""`
# and leaves `fewshot_delimiter` at the TaskConfig default "\n\n".
DOC_TO_TEXT = "Q: {{input}}\nA: Let's think step by step.\n"
_FEWSHOT_DELIMITER = "\n\n"
_TARGET_DELIMITER = ""
NUM_FEWSHOT = 3
# `generation_kwargs.until` of `_cot_fewshot_template_yaml`.
STOP_SEQUENCES = ("</s>", "Q", "\n\n")
# `filter_list` "get-answer" of `_cot_fewshot_template_yaml`; `RegexFilter` falls back to "[invalid]".
ANSWER_RE = re.compile(r"(?<=the answer is )(.*)(?=.)")
INVALID = "[invalid]"
HELDOUT = 0.5


def render_prompt(fewshot: Mapping[str, Any], question: str) -> str:
    """lm-eval's plain-text `fewshot_context(doc, num_fewshot=3)` for one `bbh_cot_fewshot_<subtask>` doc."""
    if fewshot.get("doc_to_text") != DOC_TO_TEXT or fewshot.get("fewshot_config", {}).get("sampler") != "first_n":
        raise ValueError("BBH cot_fewshot config is not the pinned template; re-review the transcription")
    samples = list(fewshot["fewshot_config"]["samples"])[:NUM_FEWSHOT]
    if len(samples) != NUM_FEWSHOT:
        raise ValueError(f"BBH cot_fewshot config holds {len(samples)} exemplars, expected {NUM_FEWSHOT}")
    parts = [str(fewshot["description"])]
    for sample in samples:
        parts.append(DOC_TO_TEXT.replace("{{input}}", str(sample["input"])) + _TARGET_DELIMITER + str(sample["target"]) + _FEWSHOT_DELIMITER)
    parts.append(DOC_TO_TEXT.replace("{{input}}", question))
    return "".join(parts)


def extract_answer(text: str) -> str:
    """The `get-answer` filter output for one raw generation, after the backend's stop-sequence cut."""
    for stop in STOP_SEQUENCES:
        # `postprocess_generated_text`: `generation.split(term)[0]` for each stop term in order.
        cut = text.find(stop)
        if cut >= 0:
            text = text[:cut]
    match = ANSWER_RE.search(text)  # `findall(...)[0]`: the first match.
    return match.group(1).strip() if match else INVALID


def grade_answer(pred_text: str, gold_target: str) -> bool:
    """lm-eval `exact_match` of the filtered response against the BBH target."""
    # numpy unicode arrays drop trailing NUL characters before comparing (upstream compares np.asarray values).
    return extract_answer(pred_text).rstrip("\x00") == gold_target.rstrip("\x00")


def _output_text(output: Any) -> str:
    if isinstance(output, Mapping):
        raw = output.get("text", "")
        return raw if isinstance(raw, str) else ""
    return output if isinstance(output, str) else ""


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    if output is None:
        return {"score": 0.0, "exact": 0.0}
    gold = str(answer["final"] if isinstance(answer, Mapping) else answer)
    hit = float(grade_answer(_output_text(output), gold))
    return {"score": hit, "exact": hit}


def published_split(subtask: str, question: str) -> str:
    """The split this item was first published in, before its prompt carried upstream's few-shot context.

    `dataset.write` drew it from the content digest of the original payload (the bare question). It is
    frozen here so that re-rendering the prompt moves no case between `dev` and `heldout`.
    """
    content = public_content({"data": {"subtask": subtask}, "prompt": question.strip()})
    fraction = int.from_bytes(hashlib.blake2b(content.encode(), digest_size=8).digest(), "big") / 2**64
    return "heldout" if fraction < HELDOUT else "dev"


def read(raw: Path) -> Iterator[declarative.QAItem]:
    for subtask, _ in SUBTASK_SHA256:
        fewshot = yaml.safe_load((raw / f"cot_fewshot_{subtask}.yaml").read_text(encoding="utf-8"))
        if fewshot.get("dataset_name") != subtask:
            raise ValueError(f"BBH few-shot config for {subtask!r} names {fewshot.get('dataset_name')!r}")
        for idx, row in enumerate(declarative.read_records(raw, f"{subtask}.parquet")):
            question = str(row["input"])
            target = str(row["target"])
            if not question.strip() or not target.strip():
                raise ValueError(f"BBH {subtask}[{idx}]: empty input or target")
            yield declarative.QAItem(
                id=f"bbh-{subtask}-{idx:03d}",
                prompt=render_prompt(fewshot, question),
                answer={"final": target, "subtask": subtask},
                split=published_split(subtask, question),
                band=subtask,
                data={"subtask": subtask},
            )


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Answer every case in the exemplars' closing format, which the `get-answer` filter reads."""
    return FunctionSolver(
        name="bbh-gold",
        generate_fn=lambda case, _root: SolveResult(output={"text": f"So the answer is {answers[case.id]['final']}."}),
    )


SCORER_NOTE = (
    "lm-evaluation-harness bbh_cot_fewshot: 3-shot CoT prompt, response cut at the first '</s>', 'Q' or blank "
    "line (the task's stop sequences), then the first 'the answer is X' (lowercase, the line's last character "
    "dropped) must equal the target exactly. Headline: mean of `exact` (the group's size-weighted exact_match). "
    "Upstream quirk kept: the 7 reasoning_about_colored_objects items whose target is '(Q)' always score 0, since "
    "the 'Q' stop sequence cuts every answer to them (the gold solver reaches 6504/6511). Not reproduced: "
    "greedy decoding (temperature 0) and the 1024-token generation cap, which BenchRunner "
    "cannot impose on a solver; the backend's own EOS stop string (model-specific) is not applied."
)

BENCHMARK = dataclasses.replace(
    declarative.qa_benchmark(
        "bbh",
        read,
        grader=grade,
        area="Formal systems",
        mission="Answer the last question of the BIG-Bench Hard few-shot chain-of-thought prompt, in the format of its examples.",
        sources=SOURCES,
        licence="MIT",
        heldout=HELDOUT,
        metric="exact",
        # Expected `exact` of a uniform guess among each item's answer options, averaged over all 6,511 items
        # (1/n for lettered options, 1/2 for binary subtasks, 0 for the 4 free-form subtasks).
        scale=score.Scale(floor=0.2626, ceiling=1.0, exact_ceiling=True, pass_value=1.0),
        upstream=UpstreamPin(
            provenance=ProvenanceClass.UPSTREAM_DERIVED,
            repo="EleutherAI/lm-evaluation-harness",
            commit=LMEVAL_COMMIT,
            dataset_revision=COMMIT,
            reviewed_at=LMEVAL_COMMIT,
            scorer_symbol=SCORER_SYMBOL,
        ),
        gold_solver=gold_solver,
    ),
    scorer_note=SCORER_NOTE,
    uncredited_references=7,  # the `(Q)` targets: lm-eval's `Q` stop sequence cuts every answer to them
)
