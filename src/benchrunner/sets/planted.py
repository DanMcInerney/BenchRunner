"""A benchmark made on the spot, with answers known by construction.

It is the reference for adding a real one: `read` yields cases and their answers, and
`closed.benchmark` supplies the rest. Its tables are generated, so no model has seen them,
and it can be made with a leak planted in it, which is how the audit is tested.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .. import closed
from ..dataset import Case
from ..types import ProvenanceClass, UpstreamPin

SYLLABLES = ("ka", "lo", "mi", "ren", "tsu", "vor", "zel", "qua", "pim", "dax", "hul", "bry", "nes", "tok", "wim", "gar")
PROPERTIES = ("weight in kilograms", "height in centimetres", "price in credits", "age in days")


def planted(cases: int = 240, seed: int = 0, items: int = 6, tell: float = 0.0, first: float = 0.0) -> Iterator[tuple[Case, list[int]]]:
    """Tables of made-up items, each with three questions whose answers follow from the table.

    `tell` is how often the right option of a question is made the longest one, and
    `first` how often it is left in first place: the two leaks an audit must find. With
    both at zero the benchmark gives nothing away.
    """
    rng = np.random.default_rng(seed)
    for number in range(cases):
        prop = str(rng.choice(PROPERTIES))
        what = prop.split(" in ")[0]
        values = rng.permutation(np.arange(10, 10 + items * 7, 7)) + rng.integers(0, 4, size=items)
        largest, smallest = int(np.argmax(values)), int(np.argmin(values))
        names = _names(rng, items, long=largest if rng.random() < tell else None)
        table = "\n".join(f"{name}: {int(value)}" for name, value in zip(names, values, strict=True))
        a, b = (int(i) for i in rng.choice(items, size=2, replace=False))
        questions = [
            (f"Which item has the largest {what}?", names, largest),
            (f"Which item has the smallest {what}?", names, smallest),
            (f"Is the {what} of {names[a]} greater than that of {names[b]}?", ["Yes", "No"], 0 if values[a] > values[b] else 1),
        ]
        kept = rng.random() < first
        if kept:
            questions = [(prompt, [options[answer], *(o for i, o in enumerate(options) if i != answer)], 0) for prompt, options, answer in questions[:2]]
        yield closed.pair(f"table-{number}", f"Each line gives an item and its {prop}.\n{table}", questions, seed=seed, fixed=kept)


def _names(rng: np.random.Generator, count: int, long: int | None) -> list[str]:
    names: list[str] = []
    while len(names) < count:
        name = "".join(rng.choice(SYLLABLES, size=2)).capitalize() + f"-{int(rng.integers(10, 99))}"
        if name not in names:
            names.append(name)
    if long is not None:
        names[long] += "-" + "".join(rng.choice(SYLLABLES, size=2))
    return names


def read(raw: Path) -> Iterator[tuple[Case, list[int]]]:
    """The benchmark's cases. It has no source files, so the directory is not read."""
    return planted()


BENCHMARK = closed.benchmark(
    "planted",
    read,
    area="Synthetic",
    licence="MIT",
    upstream=UpstreamPin(
        provenance=ProvenanceClass.HARNESS_DERIVED,
        upstream=False,
        dataset_revision="e9bdf0ddd455d2771204d69cadf27f951341129e40e32750fa870328ca8400ff",
        scorer_symbol="benchrunner.closed.grade",
    ),
)
