"""VideoGameBench Open JS-DOS (`alexzhang13/videogamebench`): 4 open DOS titles across realtime and lite modes.

Upstream of record:
- Code & configs: `alexzhang13/videogamebench` @ `faab53179cb4babdd102f35cb83c24a5f2c29d05` (MIT licence).
- Evaluator: `src/vgbench_evaluator.py::BaseVGBenchEvaluator._check_checkpoint_progress` + `src/utils.py::hash_image`
  (`imagehash.average_hash`, Hamming distance `<= threshold`, `(50, 0, 640, 400)` DOS viewport crop).
- Games (4 open JS-DOS titles with both HTTP-200 `cdn.dos.zone` bundles and public `checkpoints/` PNGs):
  `doom2` (30 checkpoints, threshold 8), `civ` (1 checkpoint, threshold 10),
  `incredible-machine` (14 checkpoints, threshold 10), `need_for_speed` (9 checkpoints, threshold 10).
- Headline metric: `progress` = highest reached checkpoint / total checkpoints in `[0, 1]`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any

from .. import episode, score
from ..dataset import Case, Source
from ..envs.videogamebench_dos import (
    CHECKPOINT_HASHES,
    GAMES,
    MAX_STEPS,
    MODES,
    SCORER_SYMBOL,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    check_ready,
    encode_seed,
    load_game_specs,
    make_env,
    score_frame_hashes,
)
from ..runner import Record
from ..types import ProvenanceClass, ScoringError, UpstreamPin

_RAW = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/configs"

SOURCES: tuple[Source, ...] = (
    Source(file="doom2_config.yaml", url=f"{_RAW}/doom2/config.yaml", sha256="94a5636a9e134c55583a2ecbcab7bd33a89dc6d049334897886ae896377491db"),
    Source(file="doom2_prompt.txt", url=f"{_RAW}/doom2/prompt.txt", sha256="acfb3e7f1eca4b5cddd954b00eff9f5600b6a8f0bc4a27af16dfdbae323c6834"),
    Source(file="doom2_preload.txt", url=f"{_RAW}/doom2/preload.txt", sha256="99dc87dde721df1a7e39f12494e7e7b4cc268ae32a990cd38c73431a095b26b7"),
    Source(file="civ_config.yaml", url=f"{_RAW}/civ/config.yaml", sha256="488bb098db5c23033bd0cbea2773ecddb2e3bbff3943553e9d6e3a607223734a"),
    Source(file="civ_prompt.txt", url=f"{_RAW}/civ/prompt.txt", sha256="fbd47d37017d0a92fc3c8c03f7656b969e8b5fd185114c24f92100fe2907016f"),
    Source(file="civ_preload.txt", url=f"{_RAW}/civ/preload.txt", sha256="7d7bd045f8d185330d055605b805a45b9c42e8a7156bdc40f3481fcf18abab42"),
    Source(
        file="incredible_machine_config.yaml",
        url=f"{_RAW}/incredible-machine/config.yaml",
        sha256="d46ccd34be4868564e5847d81107462bd21a892dee7f06f632ff074df005e801",
    ),
    Source(
        file="incredible_machine_prompt.txt",
        url=f"{_RAW}/incredible-machine/prompt.txt",
        sha256="eb430af4e57a7d7eaaf595332631db3e59959c598aafd60a9bc19ff5cdd53ae4",
    ),
    Source(
        file="incredible_machine_preload.txt",
        url=f"{_RAW}/incredible-machine/preload.txt",
        sha256="d920d9e3c523678c8019bb6f0bed14c5830c02cc2b6b8954a05bf8c70c5d06e0",
    ),
    Source(
        file="need_for_speed_config.yaml",
        url=f"{_RAW}/need_for_speed/config.yaml",
        sha256="b7e15379713996248f1b13c578fb0ce10e9eaba1b0e3e6380f3943d9bbd18aa7",
    ),
    Source(
        file="need_for_speed_prompt.txt",
        url=f"{_RAW}/need_for_speed/prompt.txt",
        sha256="4b183726c51802846b5622a58b0903f98fd84d21168bc4941644254a0099d8d3",
    ),
    Source(
        file="need_for_speed_preload.txt",
        url=f"{_RAW}/need_for_speed/preload.txt",
        sha256="6041bc3027aa4ec2e84e23a443d63dd8b975141bf6ab689bc84423a8af3c4fdc",
    ),
)

SCORER_NOTE = (
    "Reproduces alexzhang13/videogamebench BaseVGBenchEvaluator._check_checkpoint_progress + hash_image "
    "(8x8 grayscale LANCZOS average_hash verified bit-for-bit against imagehash==5.0.3, Hamming distance <= threshold, "
    "forward-skipping checkpoint progression, and (50, 0, 640, 400) DOS crop). Covers the 4 open JS-DOS titles with "
    "both HTTP-200 cdn.dos.zone bundles and public checkpoints/ PNGs (doom2, civ, incredible-machine, need_for_speed); "
    "Game Boy titles (manual copyrighted ROMs) and DOS titles without public checkpoints are excluded. "
    "Departures: (1) episode cap defaults to 200 decisions (vs upstream CLI default 15,000) to fit bounded evaluations; "
    "(2) checkpoint reference hashes are precomputed at UPSTREAM_COMMIT rather than downloading 50 MB of PNGs during ingest."
)


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    specs = load_game_specs(raw)
    for split_seed, br_split in ((0, "dev"), (1, "heldout")):
        for mode in MODES:
            for game in GAMES:
                cfg = specs[game]
                seed = encode_seed(game, mode, split_seed)
                case_id = f"{game}-{mode}-s{split_seed}"
                payload = {
                    "seed": seed,
                    "game": game,
                    "mode": mode,
                    "split_seed": split_seed,
                    "threshold": int(cfg["threshold"]),
                    "press_key_delay_ms": int(cfg["press_key_delay_ms"]),
                    "bundle_url": str(cfg["bundle_url"]),
                    "prompt": str(cfg["prompt"]),
                    "checkpoints_total": len(CHECKPOINT_HASHES[game]),
                    "max_steps": MAX_STEPS,
                }
                answer = {
                    "game": game,
                    "mode": mode,
                    "threshold": int(cfg["threshold"]),
                    "checkpoints": list(CHECKPOINT_HASHES[game]),
                    "band": mode,
                }
                yield Case(id=case_id, payload=payload, group=case_id, split=br_split), answer


def grade(case: Case, output: Any, answer: Any) -> dict[str, float]:
    """Grade a VideoGameBench JS-DOS episode by replaying recorded frame hashes through upstream's checkpoint rule."""
    if output is None:
        return {"progress": 0.0, "completed": 0.0}
    if not isinstance(output, Mapping):
        raise ScoringError(f"videogamebench_dos expected mapping output, got {type(output).__name__}")
    upstream = output.get("upstream") if isinstance(output.get("upstream"), Mapping) else output

    checkpoints = (
        answer.get("checkpoints")
        if isinstance(answer, Mapping) and isinstance(answer.get("checkpoints"), Sequence)
        else CHECKPOINT_HASHES.get(str(case.payload.get("game", "")), ())
    )
    threshold = int(
        answer.get("threshold", case.payload.get("threshold", 10))
        if isinstance(answer, Mapping)
        else case.payload.get("threshold", 10)
    )

    frame_hashes = upstream.get("frame_hashes")
    if isinstance(frame_hashes, Sequence) and not isinstance(frame_hashes, (str, bytes)):
        return score_frame_hashes(checkpoints, [str(h) for h in frame_hashes], threshold=threshold)

    if "progress" in upstream and isinstance(upstream["progress"], (int, float)):
        prog = float(upstream["progress"])
        if not (0.0 <= prog <= 1.0):
            raise ScoringError(f"videogamebench_dos progress out of [0, 1]: {prog}")
        return {
            "progress": prog,
            "completed": float(bool(upstream.get("completed", prog >= 1.0))),
        }

    return {"progress": 0.0, "completed": 0.0}


def summary(cases: Sequence[Case], _answers: Mapping[str, Any], records: Mapping[str, Record]) -> dict[str, float]:
    """Mean checkpoint progress overall, by mode (`realtime`/`lite`), and per game."""
    scored: list[tuple[Case, Mapping[str, float]]] = []
    for case in cases:
        rec = records.get(case.id)
        if rec is None or not getattr(rec, "metrics", None) or "progress" not in rec.metrics:
            continue
        scored.append((case, rec.metrics))
    if not scored:
        return {}
    out: dict[str, float] = {
        "mean_progress": fmean(float(m["progress"]) for _, m in scored),
        "completion_rate": fmean(float(m.get("completed", float(float(m["progress"]) >= 1.0))) for _, m in scored),
    }
    for mode in MODES:
        vals = [float(m["progress"]) for c, m in scored if c.payload.get("mode") == mode]
        if vals:
            out[f"{mode}_progress"] = fmean(vals)
    for game in GAMES:
        vals = [float(m["progress"]) for c, m in scored if c.payload.get("game") == game]
        if vals:
            out[f"game_{game.replace('-', '_')}"] = fmean(vals)
    return out


_EPISODE = episode.episode_benchmark(
    "videogamebench_dos",
    area="Games and contests",
    make_env=make_env,
    mission=(
        "Play 4 real-time and lite-mode DOS games (DOOM II, Civilization, The Incredible Machine, Need for Speed) "
        "in JS-DOS from raw pixel screenshots using keyboard and mouse controls to reach visual checkpoints."
    ),
    dev=(0,),
    heldout=(1,),
    max_ticks=MAX_STEPS,
    question="Which keyboard or mouse control action advances through the DOS game checkpoints?",
    metric="progress",
    scale=score.Scale(floor=0.0, ceiling=1.0, worst=0.0),
    licence="MIT (harness); game bundles under respective owners' terms",
    summary=summary,
    sources=SOURCES,
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo=UPSTREAM_REPO,
        commit=UPSTREAM_COMMIT,
        reviewed_at=UPSTREAM_COMMIT,
        dataset_revision=UPSTREAM_COMMIT,
        scorer_symbol=SCORER_SYMBOL,
    ),
    scorer_note=SCORER_NOTE,
    check_ready=check_ready,
)

BENCHMARK = replace(
    _EPISODE,
    read=read,
    grade=grade,
    execution_mode="inproc",
    env_passthrough=("PLAYWRIGHT_BROWSERS_PATH", "HOME"),
    grading_revision=f"{UPSTREAM_COMMIT}:dos4:s{MAX_STEPS}",
)

__all__ = ["BENCHMARK", "SOURCES", "check_ready", "grade", "read", "summary"]
