"""LIBERO (Lifelong Robot Learning) manipulation benchmark wrapper & external-venv launcher.

Upstream: Lifelong-Robot-Learning/LIBERO (MIT, Liu et al. NeurIPS 2023). Wraps all 40
canonical VLA manipulation tasks across `libero_spatial`, `libero_object`, `libero_goal`,
and `libero_10` using official `.pruned_init` states and BDDL `check_success()` grading.
The player gets the camera pictures and arm readings LIBERO evaluates a policy on, never object positions.
Runs inside an isolated persistent worker process (supporting dedicated LIBERO venvs via
`LIBERO_PYTHON` / `LIBERO_ROOT` or an active Python environment with `libero` installed).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from ..pool import ExternalSubprocessEnv
from ..types import Misconfigured
from ._robotics import has_module, hold_policy


@dataclass(frozen=True)
class LiberoTask:
    """Declarative metadata for one official LIBERO task."""

    suite: str
    task_id: int
    name: str
    language: str


TASKS: tuple[LiberoTask, ...] = (
    # libero_spatial (10)
    LiberoTask("libero_spatial", 0, "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate", "pick up the black bowl between the plate and the ramekin and place it on the plate"),
    LiberoTask("libero_spatial", 1, "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate", "pick up the black bowl next to the ramekin and place it on the plate"),
    LiberoTask("libero_spatial", 2, "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate", "pick up the black bowl from table center and place it on the plate"),
    LiberoTask("libero_spatial", 3, "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate", "pick up the black bowl on the cookie box and place it on the plate"),
    LiberoTask("libero_spatial", 4, "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate", "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate"),
    LiberoTask("libero_spatial", 5, "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate", "pick up the black bowl on the ramekin and place it on the plate"),
    LiberoTask("libero_spatial", 6, "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate", "pick up the black bowl next to the cookie box and place it on the plate"),
    LiberoTask("libero_spatial", 7, "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate", "pick up the black bowl on the stove and place it on the plate"),
    LiberoTask("libero_spatial", 8, "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate", "pick up the black bowl next to the plate and place it on the plate"),
    LiberoTask("libero_spatial", 9, "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate", "pick up the black bowl on the wooden cabinet and place it on the plate"),
    # libero_object (10)
    LiberoTask("libero_object", 0, "pick_up_the_alphabet_soup_and_place_it_in_the_basket", "pick up the alphabet soup and place it in the basket"),
    LiberoTask("libero_object", 1, "pick_up_the_cream_cheese_and_place_it_in_the_basket", "pick up the cream cheese and place it in the basket"),
    LiberoTask("libero_object", 2, "pick_up_the_salad_dressing_and_place_it_in_the_basket", "pick up the salad dressing and place it in the basket"),
    LiberoTask("libero_object", 3, "pick_up_the_bbq_sauce_and_place_it_in_the_basket", "pick up the bbq sauce and place it in the basket"),
    LiberoTask("libero_object", 4, "pick_up_the_ketchup_and_place_it_in_the_basket", "pick up the ketchup and place it in the basket"),
    LiberoTask("libero_object", 5, "pick_up_the_tomato_sauce_and_place_it_in_the_basket", "pick up the tomato sauce and place it in the basket"),
    LiberoTask("libero_object", 6, "pick_up_the_butter_and_place_it_in_the_basket", "pick up the butter and place it in the basket"),
    LiberoTask("libero_object", 7, "pick_up_the_milk_and_place_it_in_the_basket", "pick up the milk and place it in the basket"),
    LiberoTask("libero_object", 8, "pick_up_the_chocolate_pudding_and_place_it_in_the_basket", "pick up the chocolate pudding and place it in the basket"),
    LiberoTask("libero_object", 9, "pick_up_the_orange_juice_and_place_it_in_the_basket", "pick up the orange juice and place it in the basket"),
    # libero_goal (10)
    LiberoTask("libero_goal", 0, "open_the_middle_drawer_of_the_cabinet", "open the middle drawer of the cabinet"),
    LiberoTask("libero_goal", 1, "put_the_bowl_on_the_stove", "put the bowl on the stove"),
    LiberoTask("libero_goal", 2, "put_the_wine_bottle_on_top_of_the_cabinet", "put the wine bottle on top of the cabinet"),
    LiberoTask("libero_goal", 3, "open_the_top_drawer_and_put_the_bowl_inside", "open the top drawer and put the bowl inside"),
    LiberoTask("libero_goal", 4, "put_the_bowl_on_top_of_the_cabinet", "put the bowl on top of the cabinet"),
    LiberoTask("libero_goal", 5, "push_the_plate_to_the_front_of_the_stove", "push the plate to the front of the stove"),
    LiberoTask("libero_goal", 6, "put_the_cream_cheese_in_the_bowl", "put the cream cheese in the bowl"),
    LiberoTask("libero_goal", 7, "turn_on_the_stove", "turn on the stove"),
    LiberoTask("libero_goal", 8, "put_the_bowl_on_the_plate", "put the bowl on the plate"),
    LiberoTask("libero_goal", 9, "put_the_wine_bottle_on_the_rack", "put the wine bottle on the rack"),
    # libero_10 (10)
    LiberoTask("libero_10", 0, "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket", "put both the alphabet soup and the tomato sauce in the basket"),
    LiberoTask("libero_10", 1, "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket", "put both the cream cheese box and the butter in the basket"),
    LiberoTask("libero_10", 2, "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it", "turn on the stove and put the moka pot on it"),
    LiberoTask("libero_10", 3, "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it", "put the black bowl in the bottom drawer of the cabinet and close it"),
    LiberoTask("libero_10", 4, "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate", "put the white mug on the left plate and put the yellow and white mug on the right plate"),
    LiberoTask("libero_10", 5, "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy", "pick up the book and place it in the back compartment of the caddy"),
    LiberoTask("libero_10", 6, "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate", "put the white mug on the plate and put the chocolate pudding to the right of the plate"),
    LiberoTask("libero_10", 7, "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket", "put both the alphabet soup and the cream cheese box in the basket"),
    LiberoTask("libero_10", 8, "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove", "put both moka pots on the stove"),
    LiberoTask("libero_10", 9, "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it", "put the yellow and white mug in the microwave and close it"),
)

MAX_TICKS = 120
DEV_SEEDS: tuple[int, ...] = tuple(range(0, len(TASKS)))
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(len(TASKS), len(TASKS) * 3))
_WORKER_SCRIPT = Path(__file__).resolve().with_name("_libero_worker.py")


def resolve_seed(seed: int) -> tuple[LiberoTask, int]:
    """Deterministically map a benchmark integer seed to `(LiberoTask, init_idx)`."""
    idx = int(seed) % len(TASKS)
    init_idx = (int(seed) // len(TASKS)) % 50
    return TASKS[idx], init_idx


def case_id_for_seed(seed: int) -> str:
    task, init_idx = resolve_seed(seed)
    return f"{task.suite}-{task.task_id:02d}-i{init_idx}"


def band_for_seed(seed: int) -> str:
    task, _ = resolve_seed(seed)
    return task.suite


def resolve_runtime() -> tuple[Path, Path | None]:
    """Locate `(python_executable, optional_libero_repo)` via env vars or active venv."""
    explicit_py = os.environ.get("LIBERO_PYTHON")
    explicit_root = os.environ.get("LIBERO_ROOT")
    root = Path(explicit_root).expanduser() if (explicit_root and explicit_root.strip()) else None

    if explicit_py is not None:
        py = Path(explicit_py).expanduser() if explicit_py.strip() else Path()
        if not explicit_py.strip() or not py.is_file():
            raise Misconfigured(
                f"LIBERO_PYTHON={explicit_py!r} does not point to a valid Python executable"
            )
        return py, root

    if has_module("libero"):
        return Path(sys.executable), root

    raise Misconfigured(
        "libero runtime not found; install `libero` in the active environment or set "
        "LIBERO_PYTHON=/path/to/libero-env/bin/python and LIBERO_ROOT=/path/to/LIBERO"
    )


def check_ready() -> None:
    """Verify LIBERO Python interpreter and BDDL task files are available, else raise `Misconfigured`."""
    py, root = resolve_runtime()
    if not py.is_file():
        raise Misconfigured(f"libero Python executable not found: {py}")
    if root is not None and not (root / "libero" / "libero" / "bddl_files").is_dir():
        raise Misconfigured(f"LIBERO BDDL directory missing under {root}")


class LiberoEnvFactory:
    """Picklable `make_env` callable advertising its external-venv persistent worker spec to `SimPool`."""

    def external_worker_spec(self) -> tuple[tuple[str, ...], dict[str, str], str]:
        py, root = resolve_runtime()
        env_extra: dict[str, str] = {}
        if root is not None:
            existing = os.environ.get("PYTHONPATH", "")
            env_extra["PYTHONPATH"] = f"{root}{os.pathsep}{existing}" if existing else str(root)
        return (str(py), str(_WORKER_SCRIPT)), env_extra, "libero"

    def __call__(self) -> ExternalSubprocessEnv:
        cmd, env_extra, group = self.external_worker_spec()
        return ExternalSubprocessEnv(cmd, env_extra=env_extra, name=group)


MAKE_ENV = LiberoEnvFactory()
POLICIES = {"hold": hold_policy}

__all__ = [
    "DEV_SEEDS",
    "HELDOUT_SEEDS",
    "MAKE_ENV",
    "MAX_TICKS",
    "POLICIES",
    "TASKS",
    "LiberoEnvFactory",
    "LiberoTask",
    "band_for_seed",
    "case_id_for_seed",
    "check_ready",
    "hold_policy",
    "resolve_runtime",
    "resolve_seed",
]
