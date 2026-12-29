"""Non-catalog, medium-level OpenRA-Bench development scenarios, using a pinned Rust worker."""

import json
import os
import subprocess
from pathlib import Path

from ..episode import episode_benchmark
from ..pool import ExternalSubprocessEnv
from ..sandbox import worker_env
from ..types import Misconfigured, ProvenanceClass, UpstreamPin

BENCH_COMMIT = "dac8bc3c0b2218acbbae299bfd694eb17a49022d"
RUST_COMMIT = "4c36ef9256436860835e29e11d6b3e602b6f02e7"
# Screened medium-level dev-full split. No training, confirm or quarantined packs.
DEV = (
    "action-multiunit-coordination",
    "action-sequenced-execution",
    "artofwar-indirect-approach",
    "artofwar-sequenced-citadel",
    "build-defensive-skirt-corners",
    "build-power-down-defensive",
    "build-power-online-first",
    "build-production-throughput-multibuilding",
    "build-repair-priority-under-fire",
    "build-sell-and-rebuild-elsewhere",
    "build-sequence-tech-cheapest",
    "build-tech-skip-decision",
    "combat-flanking-attack",
    "combat-focus-fire-priority",
    "combat-formation-tank-wedge",
    "combat-hold-chokepoint",
    "combat-kite-and-pull",
    "combat-naval-shore-strike",
    "combat-protect-vip-escort",
    "combat-retreat-after-engagement",
    "combat-rocket-soldier-anti-vehicle",
    "combat-stance-mgmt-attack",
    "combat-suicide-charge-mission",
    "combat-target-priority-highvalue",
    "coord-converge-on-target",
    "coord-relay-vision-chain",
    "coordination-staggered-window",
    "def-bridge-chokepoint",
    "def-in-depth",
    "def-multi-direction",
    "def-position-expected-direction",
    "def-stance-mgmt-hold-then-attack",
    "def-surprise-flank-react",
    "def-while-building",
    "defense-rush-survive",
    "econ-burn-rate-management",
    "econ-buy-vs-build-decision",
    "econ-deny-enemy-expansion",
    "econ-harvester-pathing-optimization",
    "econ-mine-and-grow",
    "econ-multi-patch-allocation",
    "econ-quantitative-vs-qualitative-spend",
    "econ-recover-from-zero-cash",
    "econ-second-base-race",
    "econ-silo-vs-spend",
    "economy-harvest-investment",
    "economy-harvest-timebox",
    "economy-investment",
    "expansion-aggro-3-base-greedy",
    "expansion-balanced-2-base-defended",
    "harass-response-preserve",
    "lh-credit-only-final-phase",
    "lh-defense-tech-second-base",
    "lh-opening-to-defense-to-counter",
    "lh-opening-to-tech-to-army",
    "lh-progression-stage-locked",
    "lh-tech-pivot-attack",
    "lh-tech-rush-vs-army-rush",
    "maint-repair-priority-order",
    "mcv-deploy-near-resource",
    "mcv-deploy-relocate-under-pressure",
    "mcv-deploy-third-base",
    "mfb-mirror-base-east-west",
    "mfb-rotating-production-pressure",
    "mfb-tech-base-vs-economy-base",
    "mfb-two-base-simultaneous",
    "mid-tech-switch-on-scout",
    "perception-count-the-threat",
    "power-budget-online",
    "proc-instruction-following-edge-case",
    "proc-no-attack-passive-only",
    "proc-ordered-action-strict",
    "proc-strict-toolban-fidelity",
    "proc-tool-use-multi-distractor",
    "proc-tool-use-with-distractor",
    "reasoning-risk-route",
    "rush-hour",
    "scout-count-defenders",
    "scout-cycle-keep-info-fresh",
    "scout-deny-enemy-vision",
    "scout-detect-enemy-tech",
    "scout-far-frontier",
    "scout-multiple-fog-areas",
    "scout-track-enemy-movement",
    "spec-thief-steal-cash",
    "strategy-dilemma",
    "strategy-trilemma",
    "tech-balanced-econ-then-tech",
    "tempo-strike-window",
    "tp-rush-multi-objective",
    "tp-rush-objective-very-fast",
    "tp-survive-and-strike-at-window",
)


def _root() -> Path:
    return Path(os.environ.get("OPENRA_RUNTIME", Path.home() / "openra_runtime")).resolve()


def check_ready() -> None:
    root = _root()
    if not (root / ".venv/bin/python").is_file():
        raise Misconfigured("Set OPENRA_RUNTIME to the directory containing .venv, OpenRA-Bench and OpenRA-Rust")
    for directory, revision in (("OpenRA-Bench", BENCH_COMMIT), ("OpenRA-Rust", RUST_COMMIT)):
        result = subprocess.run(["git", "-C", str(root / directory), "rev-parse", "HEAD"],
                                capture_output=True, text=True, env=worker_env(), timeout=10)
        if result.stdout.strip() != revision:
            raise Misconfigured(f"{directory} must be at {revision}")


class Factory:
    def external_worker_spec(self) -> tuple[tuple[str, ...], dict[str, str], str]:
        root = _root()
        return ((str(root / ".venv/bin/python"), str(Path(__file__).with_name("_openra_worker.py"))),
                {"OPENRA_ROOT": str(root / "OpenRA-Bench"), "OPENRA_PACKS": json.dumps(DEV)}, "openra_bench")

    def __call__(self) -> ExternalSubprocessEnv:
        cmd, env, group = self.external_worker_spec()
        return ExternalSubprocessEnv(cmd, env_extra=env, name=group)


BENCHMARK = episode_benchmark(
    "openra_bench", area="Games and contests", make_env=Factory(),
    mission="Complete the Red Alert scenario objective within its game clock.",
    dev=tuple(range(len(DEV))), heldout=(), case_id=DEV.__getitem__, max_ticks=5000,
    meta=lambda i: {"scenario": DEV[i], "level": "medium", "game_seed": 0},
    question="Which legal team order advances the objective?", metric="win",
    execution_mode="external", check_ready=check_ready, licence="GPL-3.0 (external OpenRA-Bench runtime)",
    upstream=UpstreamPin(provenance=ProvenanceClass.UPSTREAM_CALLED, repo="https://huggingface.co/spaces/openra-rl/OpenRA-Bench",
        commit=BENCH_COMMIT, reviewed_at=BENCH_COMMIT, dataset_revision=f"dev-full:medium:{RUST_COMMIT}",
        scorer_symbol="openra_bench.scenarios.win_conditions.evaluate"),
    scorer_note="Upstream scenario predicates. Charge elapsed decision time at 25 Hz in three-tick Rust frames. "
    "Evaluate every two frames, counting a missed game deadline as a loss.",
)
