"""ALFWorld against upstream's executed TextWorld engine (`tests/fixtures/upstream_fidelity/alfworld.jsonl`).

The golden file was recorded by driving upstream's own `AlfredTWEnv` (alfworld@1558ba46 + textworld 1.8.0 + Fast
Downward) through six rollouts of every one of the 274 evaluation games; see its header. The rollout policies below
are the ones the recorder used: they choose only from the admissible commands they observe, so a transcription that
reproduces upstream replays the same commands and must reproduce every observation, admissible-command list and
won/done flag (compared as digests per rollout, in full for a stratified sample and the named quirks).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchrunner import dataset, episode
from benchrunner.envs import alfworld as alf
from benchrunner.sets import alfworld as alf_set

FIXTURE = Path(__file__).parent / "fixtures" / "upstream_fidelity" / "alfworld.jsonl"
REPO_DATA = Path(__file__).resolve().parents[1] / "local" / "data"
HEADER, *ROWS = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
RULES = next(r for r in ROWS if r["id"] == "run_rules")
GAMES = [r for r in ROWS if r["id"].startswith("game:")]
TRACES = [r for r in ROWS if r["id"].startswith("trace:")]
QUIRKS = [r for r in ROWS if r["id"].startswith("quirk:")]

# ---- the recorder's rollout policies (verbatim) ----

KINDS = ("walkthrough", "random0", "random1", "random2", "guided0", "guided1")
_INVALID_RATE = 0.12
_DETOUR_RATE = 0.3


def _pick(rng, seq):
    return seq[int(rng.random() * len(seq))]


def corrupt(rng, adm):
    """A near-miss, hostile or whitespace-padded variant of an admissible command."""
    cmd = _pick(rng, adm)
    form = int(rng.random() * 9)
    if form == 0:
        return cmd[:1].upper() + cmd[1:]
    if form == 1:
        return cmd + "."
    if form == 2:
        return "  " + cmd + "  "
    if form == 3:
        return cmd.replace(" ", "  ", 1)
    if form == 4:
        return "put " + cmd[5:].replace(" to ", " in ", 1) if cmd.startswith("move ") else "jump"
    if form == 5:
        return ""
    if form == 6:
        return cmd.rsplit(" ", 1)[0]
    if form == 7:
        return "go to cabinet 99"
    return "\t" + cmd + "\n"


class Policy:
    def __init__(self, kind, game, walkthrough):
        self.kind = kind
        self.walkthrough = list(walkthrough)
        self.i = 0
        self.rng = random.Random(f"{game}|{kind}")

    def next(self, adm):
        if self.kind == "walkthrough":
            if self.i >= len(self.walkthrough):
                return None
            self.i += 1
            return self.walkthrough[self.i - 1]
        if self.kind.startswith("guided") and self.i < len(self.walkthrough) and self.rng.random() >= _DETOUR_RATE:
            self.i += 1
            return self.walkthrough[self.i - 1]
        if self.rng.random() < _INVALID_RATE:
            return corrupt(self.rng, adm)
        return _pick(self.rng, adm)


# ---- replay ----


def _root() -> Path:
    for root in (dataset.default_data_dir(), REPO_DATA):
        if (root / "alfworld" / "raw" / alf.ZIP_NAME).is_file():
            return root / "alfworld"
    pytest.skip("alfworld raw data not ingested")


@pytest.fixture(scope="module")
def env() -> alf.ALFWorld:
    return alf.ALFWorld(_root())


def _rollout(env: alf.ALFWorld, seed: int, kind: str, until: int | None = None):
    """Yield (obs0, adm0) then one (cmd, obs, adm, won, done) per step, as the recorder logged them."""
    obs = env.reset(seed)
    adm = env.admissible()
    yield obs.text, adm
    policy = Policy(kind, env.game_path, env.walkthrough)
    done = False
    while not done and (until is None or env.steps <= until):
        cmd = policy.next(adm)
        if cmd is None:
            return
        obs, outcome = env.step(cmd)
        adm, done = env.admissible(), outcome.done
        assert outcome.success == (env.won if done else None)
        yield cmd, obs.text, adm, env.won, done


def _digest(rollout) -> tuple[str, int, int]:
    obs0, adm0 = next(rollout)
    h = hashlib.sha256(json.dumps([obs0, adm0], separators=(",", ":")).encode())
    steps, won = 0, 0
    for cmd, obs, adm, w, done in rollout:
        h.update(json.dumps([cmd, obs, adm, w, done], separators=(",", ":")).encode())
        steps, won = steps + 1, max(won, int(w))
    return h.hexdigest()[:16], won, steps


def _adm_sha(adm: list[str]) -> str:
    return hashlib.sha256(json.dumps(adm, separators=(",", ":")).encode()).hexdigest()[:12]


def test_header_and_run_rules_are_upstreams():
    pin = alf_set.BENCHMARK.upstream
    assert (HEADER["upstream_repo"], HEADER["upstream_commit"]) == (pin.repo, pin.commit)
    assert HEADER["evidence"] == "executed" and HEADER["scorer_symbol"] == pin.scorer_symbol
    assert pin.reviewed_at == pin.commit == alf.UPSTREAM_COMMIT
    bench = alf_set.BENCHMARK
    # configs/base_config.yaml max_nb_steps_per_episode, enforced both by the env (textworld Limit) and the Trial
    assert bench.max_ticks == alf.MAX_STEPS == RULES["max_nb_steps_per_episode"] == 50
    assert (len(alf_set.DEV), len(alf_set.HELDOUT)) == (RULES["games"]["valid_seen"], RULES["games"]["valid_unseen"]) == (140, 134)
    assert bench.metric == "success" and bench.scale.pass_value == 1.0
    # every expert walkthrough wins upstream on its last command and not one step earlier; no game starts won
    assert RULES["walkthroughs_won"] == RULES["walkthroughs_won_only_at_last_step"] == 274 and RULES["won0"] == 0
    assert RULES["rollouts"] == 274 * len(KINDS)
    assert len(GAMES) == 274 and {g["seed"] for g in GAMES} == set(alf_set.DEV) | set(alf_set.HELDOUT)


@pytest.mark.parametrize("row", GAMES, ids=[g["id"] for g in GAMES])
@pytest.mark.slow
def test_every_rollout_reproduces_upstream(env, row):
    env.reset(row["seed"])
    assert env.game_path.split("/")[3] == row["trial"]
    got = [_digest(_rollout(env, row["seed"], kind)) for kind in KINDS]
    assert [g[1] for g in got] == row["won"], "won flags differ"
    assert [g[2] for g in got] == row["n"], "rollout lengths differ"
    assert [g[0] for g in got] == row["d"], "observation / admissible-command digests differ"


@pytest.mark.parametrize("row", TRACES, ids=[t["id"] for t in TRACES])
@pytest.mark.slow
def test_walkthrough_text_matches_upstream(env, row):
    rollout = _rollout(env, row["seed"], row["kind"])
    assert next(rollout) == (row["obs0"], row["adm0"])
    got = [{"cmd": c, "obs": o, "adm": _adm_sha(a), "won": w, "done": d} for c, o, a, w, d in rollout]
    assert got == row["steps"]


@pytest.mark.parametrize("row", QUIRKS, ids=[q["id"] for q in QUIRKS])
@pytest.mark.slow
def test_upstream_quirks_are_reproduced(env, row):
    *_, last = _rollout(env, row["seed"], row["kind"], until=row["step"])
    assert env.steps == row["step"] + 1
    assert last == (row["cmd"], row["obs"], row["adm"], row["won"], row["done"])


@pytest.mark.slow
def test_inadmissible_command_says_nothing_happens_and_uses_a_step(env):
    obs = env.reset(0)
    assert obs.open_action and [c.id for c in obs.menu] == env.admissible()
    for n, cmd in enumerate(("fly to moon", "Look", "go to cabinet 99", ""), start=1):
        obs, outcome = env.step(cmd)
        assert (obs.text, env.steps, outcome.done, outcome.success) == (alf.NOTHING_HAPPENS, n, False, None)
    for _ in range(alf.MAX_STEPS - 4):
        obs, outcome = env.step("jump")
    assert outcome.done and outcome.success is False and outcome.reward == 0.0 and not obs.has_actions
    with pytest.raises(ValueError, match="finished"):
        env.step("look")


@pytest.mark.slow
def test_episode_grade_and_split_summary(env):
    bench = alf_set.BENCHMARK
    answers = {}
    for case, answer in bench.read(env.root / "raw"):
        answers[case.id] = answer
        if case.id in ("seed-0", "seed-1000"):
            assert set(case.payload) == {"seed"}  # no game path or walkthrough reaches the solver
    walk = episode.run_policy(env, 0, alf.walkthrough_policy, max_ticks=bench.max_ticks)
    cyc = episode.run_policy(env, 1000, alf.cycle_policy, max_ticks=bench.max_ticks)
    assert bench.grade(None, walk, answers["seed-0"])["success"] == 1.0
    assert bench.grade(None, cyc, answers["seed-1000"])["success"] == 0.0 and cyc["ticks"] == 50
    cases = [SimpleNamespace(id=i, split="dev" if i < 2 else "heldout") for i in range(5)]
    records = {i: SimpleNamespace(metrics={"success": float(i in (0, 2))}) for i in range(5)}
    assert bench.summary(cases, answers, records) == {"average_points_valid_seen": 0.5, "average_points_valid_unseen": 1 / 3}
