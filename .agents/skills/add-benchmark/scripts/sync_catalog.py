#!/usr/bin/env python3
"""Regenerate the bench-architect catalog from the live registry, or print the registry's counts.

    python .agents/skills/add-benchmark/scripts/sync_catalog.py            # rewrite catalog.md
    python .agents/skills/add-benchmark/scripts/sync_catalog.py --check    # exit 1 when it is out of date
    python .agents/skills/add-benchmark/scripts/sync_catalog.py --facts    # counts the hand-written docs restate

`catalog.md` only restates the built-in registry (`tests/test_benchmark_conformance_e2e.py` compares its area
headings, benchmark rows and suite rows with it), so the file is generated here rather than edited by hand. `--facts`
prints the numbers README, AGENTS.md and `docs/` repeat: save them before a registry change, compare afterwards, and
search the repository for each one that moved.
"""

from __future__ import annotations

import argparse
import collections
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from benchrunner.sets import BUILTIN_BENCHMARKS, SUITES, source_mode

CATALOG = Path(__file__).resolve().parents[4] / ".agents/skills/bench-architect/references/catalog.md"
# Built-ins only: an installed third-party plugin registers into `BENCHMARKS` and is not part of the catalog.
REAL = {name: bench for name, bench in BUILTIN_BENCHMARKS.items() if name != "planted"}
NAMED_UP_TO = 2  # a class this small is listed by name: its members are the exceptions a reader looks for


def tick(text: object) -> str:
    return f"`{text}`"


def tally(values: Iterable[str], *, by_name: bool = False) -> list[tuple[str, int]]:
    counts = collections.Counter(values)
    return sorted(counts.items(), key=(lambda kv: kv[0]) if by_name else (lambda kv: (-kv[1], kv[0])))


def role_names(bench) -> str:
    return ", ".join(sorted(role.name for role in bench.roles))


def counted_with_members(classify: Callable[[object], str], always: tuple[str, ...] = ()) -> str:
    """`N class` per class, naming the members of small classes and showing `always` classes even at zero."""
    parts = []
    present = tally(classify(bench) for bench in REAL.values())
    for key, count in present:
        members = sorted(name for name, bench in REAL.items() if classify(bench) == key)
        named = f" ({', '.join(map(tick, members))})" if count <= NAMED_UP_TO else ""
        parts.append(f"`{count} {key}`{named}")
    parts += [f"**`0 {key}`**" for key in always if key not in dict(present)]
    return ", ".join(parts)


def facts() -> dict[str, str]:
    with_roles = [role_names(bench) for bench in REAL.values() if bench.roles]
    return {
        "benchmarks": str(len(REAL)),
        "areas": str(len({bench.area for bench in REAL.values()})),
        "suites": str(len(SUITES)),
        "kinds": ", ".join(f"`{n} {k}`" for k, n in tally(str(bench.kind) for bench in REAL.values())),
        "sources": counted_with_members(source_mode, always=("gated", "manual")),
        "aux_benchmarks": str(len(with_roles)),
        "aux_roles": ", ".join(f"`{n}` `{k}`" for k, n in tally(with_roles)),
        "role_totals": ", ".join(f"{k} {n}" for k, n in tally(role.name for bench in REAL.values() for role in bench.roles)),
        "provenance": counted_with_members(lambda bench: str(bench.upstream.provenance)),
        "suite_sizes": ", ".join(f"@{name} {len(members)}" for name, members in SUITES.items()),
    }


def suite_row(name: str) -> str:
    chosen = [REAL[member] for member in SUITES[name]]
    kinds = ", ".join(f"{n} {k}" for k, n in tally((str(b.kind) for b in chosen), by_name=True))
    sources = ", ".join(f"{n} {k}" for k, n in tally((source_mode(b) for b in chosen), by_name=True))
    members = ", ".join(map(tick, SUITES[name]))
    return f"| `@{name}` | {len(chosen)} | {kinds} | {sources} | {sum(1 for b in chosen if b.roles)} | {members} |"


def benchmark_row(name: str) -> str:
    bench = REAL[name]
    roles = ", ".join(tick(role) for role in sorted(r.name for r in bench.roles)) or "—"
    return f"| `{name}` | `{bench.kind}` | `{source_mode(bench)}` | `{bench.metric}` | {roles} | `{bench.upstream.provenance}` |"


def render() -> str:
    f = facts()
    ungated = " No built-in benchmark needs an access token." if all(source_mode(b) != "gated" for b in REAL.values()) else ""
    lines = [
        f"# Shipped Benchmark & Suite Catalog ({f['benchmarks']} Benchmarks, {f['suites']} Suites)",
        "",
        f"Exact inventory of all **{f['benchmarks']} registered real benchmarks** (+ offline `planted` fixture) across "
        f"**{f['areas']} domain areas** and **{f['suites']} built-in suites**.{ungated}",
        "",
        f"- **Modalities:** {f['kinds']}",
        f"- **Data sources:** {f['sources']}",
        f"- **Auxiliary-LLM roles ({f['aux_benchmarks']} benchmarks):** {f['aux_roles']}",
        f"- **Provenance:** {f['provenance']}",
        "",
        f"## Built-in suites ({f['suites']})",
        "",
        "| Suite | # | Modalities | Sources | Aux-LLM | Members |",
        "| --- | --: | --- | --- | --: | --- |",
        *(suite_row(name) for name in SUITES),
        "",
        f"## All {f['benchmarks']} benchmarks by domain area",
    ]
    for area in sorted({bench.area for bench in REAL.values()}):
        names = sorted(name for name, bench in REAL.items() if bench.area == area)
        lines += [
            "",
            f"### {area} ({len(names)})",
            "",
            "| Benchmark | Kind | Source | Primary metric | Roles | Provenance |",
            "| --- | --- | --- | --- | --- | --- |",
            *map(benchmark_row, names),
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 if catalog.md differs from the registry")
    mode.add_argument("--facts", action="store_true", help="print the registry's counts and change nothing")
    args = parser.parse_args()

    if args.facts:
        print("\n".join(f"{key}: {value}" for key, value in facts().items()))
        return 0
    wanted = render()
    current = CATALOG.read_text(encoding="utf-8") if CATALOG.is_file() else ""
    if current == wanted:
        print(f"{CATALOG.name}: in step with the registry")
        return 0
    if args.check:
        print(f"{CATALOG.name}: out of date; run this script without --check", file=sys.stderr)
        return 1
    CATALOG.write_text(wanted, encoding="utf-8")
    print(f"{CATALOG.name}: rewritten from the registry")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
