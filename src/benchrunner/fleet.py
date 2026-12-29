"""One run on many machines.

Each machine runs an ordinary engine over the whole selection, so it paces itself as it would alone. The run (`lead`) has the
trials: a machine claims each as it starts, and gives back its record. So whichever machine is quick, slow or lost, a trial is
played once, and its record, its retries and the provider's limit are in one place.

A machine is `here`, or `NAME:CHECKOUT`: an SSH destination and its BenchRunner checkout, with the same code as this one, and the
benchmarks' data ingested. No two need be alike: where things are on a machine, and whether it can play, is for that machine to say.
The run starts `benchrunner join` there, at the end of an SSH line. Each line is a JSON object:

- the run's first: `argv`, the `files` it names, the `env` that `--pass-env` names, the run's `code`, and its `plans`, which the
  machine checks its own against;
- a machine's `claim` of a trial, answered `yours` or not; `refused`, once a trial's provider refused a call; and a `record`,
  with the folder of `kept` files that the run then fetches, and says `fetched`;
- the run's `free`, a trial that any machine may claim again; `stop`, as by Ctrl-C; and `over`.

A trial that breaks is played again on another machine. A lost machine's trials break. The end of its input ends a machine."""

from __future__ import annotations

import atexit
import base64
import contextlib
import hashlib
import json
import math
import os
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as Waited
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from .parallelism import TrialLimit
from .runner import Record, Stopped, Tally, append_record, build_record
from .types import Misconfigured, Status

if TYPE_CHECKING:
    from .engine import TrialJob, TrialStream

HERE = "here"
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4")
Key = tuple[str, str, int]  # a trial's benchmark, case and repeat


def code() -> str:
    """This package's code, by its contents."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*.py")):
        digest.update(str(file.relative_to(root)).encode() + b"\0" + file.read_bytes())
    return digest.hexdigest()[:16]


@dataclass(frozen=True)
class Host:
    name: str
    checkout: str = ""

    @classmethod
    def parse(cls, text: str) -> Host:
        name, _, checkout = text.partition(":")
        if text != HERE and (not name or not checkout or name.startswith("-")):  # a name that SSH would read as an option
            raise ValueError(f"--on takes `{HERE}` or NAME:CHECKOUT, an SSH destination and its BenchRunner checkout, not {text!r}")
        return cls(name, checkout)

    def command(self, line: str) -> list[str]:
        return ["bash", "-c", line] if self.name == HERE else [*SSH, self.name, f"bash -lc {shlex.quote(line)}"]

    def join(self) -> list[str]:
        if self.name == HERE:
            return [sys.executable, "-c", "from benchrunner.cli import app; app()", "join"]
        return self.command(f"cd {shlex.quote(self.checkout.removeprefix('~/'))} && exec .venv/bin/benchrunner join")

    def give_image(self, image: str) -> None:
        """Has the host hold `image` as this machine does, if it is for the host's kind of processor."""
        look = ["docker", "image", "inspect", "-f", "{{.Id}}", image]
        mine = subprocess.run([*look[:-2], "{{.Architecture}} {{.Id}}", image], capture_output=True, text=True, check=False)
        if self.name == HERE or mine.returncode:
            return
        ask = f"{shlex.join(['docker', 'version', '-f', '{{.Server.Arch}}'])}; {shlex.join(look)}"
        theirs = subprocess.run(self.command(ask), stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
        (kind, held), (runs, *has) = mine.stdout.split(), theirs.stdout.split() or [""]
        if runs == kind and has != [held]:
            with subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE) as saved:
                subprocess.run(self.command("docker load -q"), stdin=saved.stdout, stdout=subprocess.DEVNULL, check=False)

    def fetch(self, folder: str, into: Path) -> bool:
        """Copies a folder of the host's `into` a folder here."""
        into.mkdir(parents=True, exist_ok=True)
        there = Path(folder)
        with subprocess.Popen(self.command(f"tar -C {shlex.quote(str(there.parent))} -cf - {shlex.quote(there.name)}"),
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as sent:
            got = subprocess.run(["tar", "-C", str(into), "-xf", "-"], stdin=sent.stdout, check=False)
        return got.returncode == sent.returncode == 0


def _put(stream: TextIO, word: Mapping[str, Any]) -> None:
    with contextlib.suppress(OSError, ValueError):  # the other end has gone: whoever reads it says so
        stream.write(json.dumps(word) + "\n")
        stream.flush()


@dataclass
class _Machine:
    host: Host
    proc: subprocess.Popen[str]

    def say(self, **word: Any) -> None:
        assert self.proc.stdin is not None
        _put(self.proc.stdin, word)


@dataclass
class _Trial:
    job: TrialJob
    on: str | None = None  # the machine that plays it
    broke_on: list[str] = field(default_factory=list)
    refused: bool = False


class Lead:
    """The machines of a run, and what each must know to join it."""

    def __init__(self, hosts: Sequence[str], argv: Sequence[str], env: Mapping[str, str], images: Sequence[str] = ()) -> None:
        self.hosts = [Host.parse(text) for text in hosts]
        if len({host.name for host in self.hosts}) != len(self.hosts):
            raise ValueError("--on names a machine twice")
        self.argv, self.files = _with_files(argv)
        self.env, self.images = dict(env), list(images)

    def run(
        self,
        streams: Sequence[TrialStream],
        *,
        retries: int = 0,
        retry_backoff: float = 1.0,
        on_record: Callable[[str, Record], None] | None = None,
        on_workers: Callable[[int, str], None] | None = None,
        on_heartbeat: Callable[[Mapping[str, int], int, int], None] | None = None,
    ) -> dict[str, Tally]:
        by_name = {s.name: s for s in streams}
        tallies = {s.name: Counter(s.ended) for s in streams}
        trials = {job.key: _Trial(job) for s in streams for job in s.jobs}
        limits = {s.name: TrialLimit() for s in streams}
        if not trials:
            return {s.name: Tally(dict(tallies[s.name]), s.resumed) for s in streams}
        machines: dict[str, _Machine] = {}
        starting = {host.name for host in self.hosts}
        left: dict[str, str] = {}
        asked: list[tuple[str, Key]] = []
        later: list[tuple[float, Key]] = []  # trials that broke, to be played again
        heard: queue.SimpleQueue[tuple[str, dict[str, Any] | _Machine | None]] = queue.SimpleQueue()
        fetching = 0
        stops: list[int] = []

        def listen(name: str, words: TextIO) -> None:
            for word in words:
                heard.put((name, json.loads(word)))
            heard.put((name, None))

        def start(host: Host) -> None:
            for image in self.images:
                host.give_image(image)
            with (logs / f"{host.name}.log").open("ab") as log:
                proc = subprocess.Popen(host.join(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True)
            machine = _Machine(host, proc)
            heard.put((host.name, machine))
            machine.say(**hello)
            assert proc.stdout is not None
            listen(host.name, proc.stdout)

        def free(key: Key) -> None:
            """Another machine may claim it, or the same one where there is no other."""
            broke_on = trials[key].broke_on
            for machine in [m for name, m in machines.items() if name not in broke_on] or machines.values():
                machine.say(free=key)

        def ended(key: Key, rec: Record) -> None:
            trial = trials[key]
            limits[key[0]].ended(trial.refused)
            trial.broke_on.append(str(trial.on))
            trial.on, trial.refused = None, False
            append_record(by_name[key[0]].records_path, rec)
            if rec.status is Status.UNANSWERED and len(trial.broke_on) <= retries and not stops:
                later.append((time.monotonic() + min(30.0, retry_backoff * 2 ** (len(trial.broke_on) - 1)), key))
                return
            del trials[key]
            tallies[key[0]][rec.status] += 1
            if on_record is not None:
                on_record(key[0], rec)

        def fetch(host: Host, folder: str, into: Path) -> None:
            well = False
            try:
                well = host.fetch(folder, into)
            finally:
                heard.put((host.name, {"fetched": folder, "well": well}))

        def gone(name: str) -> None:
            code_ = machines.pop(name).proc.wait()
            left[name] = f"{name} left ({code_}): see machines/{name}.log"
            if on_workers is not None:
                on_workers(len(machines), left[name])
            asked[:] = [ask for ask in asked if ask[0] != name]
            for key in [key for key, trial in trials.items() if trial.on == name]:
                job = trials[key].job
                ended(key, build_record(job.case, status=Status.UNANSWERED, repeat=job.repeat, coordinate_id=job.coordinate_id,
                                        error=f"its machine was lost: {left[name]}", error_kind="Unavailable"))
            for key, trial in trials.items():  # those that broke on every machine still here
                if trial.on is None and trial.broke_on and key not in [key for _, key in later]:
                    free(key)

        def answer() -> None:
            """Every claim that can be answered now. The others wait for the provider."""
            for ask in list(asked):
                name, key = ask
                yours = key in trials and trials[key].on is None and not stops
                if yours and not limits[key[0]].room():
                    continue
                asked.remove(ask)
                if yours:
                    trials[key].on = name
                    limits[key[0]].start()
                machines[name].say(yours=yours, of=key)

        def hear(name: str, word: dict[str, Any]) -> None:
            nonlocal fetching
            if "claim" in word:
                asked.append((name, _key(word["claim"])))
            elif "refused" in word:
                key = _key(word["refused"])
                trials[key].refused = True
                if limits[key[0]].refused() and on_workers is not None:
                    on_workers(int(limits[key[0]].most), f"the provider refused {key[0]}'s solver a call")
            elif "record" in word:
                key = _key(word["of"])
                if folder := word["kept"]:
                    fetching += 1
                    fetches.submit(fetch, machines[name].host, folder, by_name[key[0]].records_path.parent / "trials")
                ended(key, Record.model_validate(word["record"]))
            elif "fetched" in word:
                fetching -= 1
                if not word["well"] and on_workers is not None:
                    on_workers(len(machines), f"{word['fetched']} on {name} could not be copied whole: it stays there until the next run")
                if name in machines:
                    machines[name].say(**word)

        def on_signal(signum: int, _frame: Any) -> None:
            stops.append(signum)
            if len(stops) > 1:
                raise KeyboardInterrupt
            heard.put(("", {"stop": True}))

        before = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
                  if signal.getsignal(sig) is not signal.SIG_IGN} if threading.current_thread() is threading.main_thread() else {}
        fetches = ThreadPoolExecutor(4, thread_name_prefix="benchrunner-fetch")
        logs = streams[0].records_path.parents[1] / "machines"
        logs.mkdir(parents=True, exist_ok=True)
        frozen = {s.name: [s.records_path.parent / name for name in ("run.json", "plan.json")] for s in streams}
        hello = {"argv": self.argv, "files": self.files, "env": self.env, "code": code(),
                 "plans": {name: {file.name: file.read_text(encoding="utf-8") for file in files} for name, files in frozen.items()}}
        beat = time.monotonic() if on_heartbeat is not None else math.inf
        try:
            for host in self.hosts:
                threading.Thread(target=start, args=(host,), name=f"benchrunner-{host.name}", daemon=True).start()
            while fetching or (trials and (machines or starting) and not (stops and not machines)):
                now = time.monotonic()
                for due in [due for due in later if due[0] <= now]:
                    later.remove(due)
                    if due[1] in trials:  # no machine that had yet to come to it has played it meanwhile
                        free(due[1])
                if now >= beat:
                    beat = now + 10.0
                    assert on_heartbeat is not None
                    on_heartbeat(Counter(t.on for t in trials.values() if t.on), sum(t.on is None for t in trials.values()), len(machines))
                try:
                    wake = min([beat, *(at for at, _ in later)])
                    name, word = heard.get(timeout=max(0.0, wake - now) if wake < math.inf else None)
                except queue.Empty:
                    continue
                if isinstance(word, _Machine):
                    machines[name] = word
                    starting.discard(name)
                    if stops:
                        word.say(stop=True)
                elif word is None:
                    gone(name)
                elif "stop" in word:
                    if on_workers is not None:
                        on_workers(0, "stopping: running trials finish first, Ctrl-C again quits now")
                    for machine in machines.values():
                        machine.say(stop=True)
                else:
                    hear(name, word)
                answer()
            for machine in machines.values():
                machine.say(over=True)
            for machine in machines.values():
                with contextlib.suppress(subprocess.TimeoutExpired):  # every trial is in: a machine slow to end keeps nobody
                    machine.proc.wait(60)
        finally:
            for sig, handler in before.items():
                signal.signal(sig, handler)
            for machine in machines.values():  # one that still plays hears that its run has gone
                with contextlib.suppress(OSError):
                    machine.proc.stdin.close()  # type: ignore[union-attr]
            fetches.shutdown(wait=False, cancel_futures=True)
        if stops:
            if stops[0] == signal.SIGINT:
                raise KeyboardInterrupt("interrupted by SIGINT")
            raise Stopped(f"interrupted by signal {stops[0]}")
        if trials:
            raise Stopped(f"no machine is left to play {len(trials)} trial(s): {'; '.join(left.values())}")
        return {s.name: Tally(dict(tallies[s.name]), s.resumed) for s in streams}


def _key(said: Sequence[Any]) -> Key:
    bench, case, repeat = said
    return bench, case, repeat


def _with_files(argv: Sequence[str]) -> tuple[list[str], list[list[str]]]:
    """The arguments, and the name and contents of each file that one names, alone or after `=`."""
    out, files = [], []
    for word in argv:
        before, eq, path = word.rpartition("=")
        if os.path.isfile(os.path.expanduser(path)):  # Path.is_file raises for a list of cases longer than a name may be
            files.append([Path(path).name, base64.b64encode(Path(path).expanduser().read_bytes()).decode()])
            word = f"{before}{eq}{{file {len(files) - 1}}}"
        out.append(word)
    return out, files


class Line:
    """A machine's end of its line to the run."""

    def __init__(self, heard: TextIO, said: TextIO, joined: Path) -> None:
        """`joined`: this machine's folder for its part in runs. This one's is gone once the run has fetched what trials left in
        it. One that a run left behind goes when the next begins."""
        joined.mkdir(parents=True, exist_ok=True)
        for old in joined.iterdir():
            try:
                os.kill(int(old.name), 0)
            except ProcessLookupError:
                shutil.rmtree(old, ignore_errors=True)
        self.root, self._said = joined / str(os.getpid()), said
        self.over = self.gone = False
        self.on_free: Callable[[Key], None] = lambda _key: None
        self.on_over: Callable[[], None] = lambda: None
        self._lock = threading.Lock()  # of all below, and of what is said
        self._claims: dict[Key, Future[bool]] = {}
        self._kept: set[str] = set()  # folders that the run is still to fetch
        self._stays = False  # one could not be fetched
        atexit.register(self._leave)
        hello = json.loads(heard.readline())
        if hello["code"] != code():
            raise Misconfigured("this checkout's code is not the run's: update it")
        os.environ.update(hello["env"])
        self.argv = hello["argv"]
        for n, (name, content) in enumerate(hello["files"]):
            file = self.root / "files" / str(n) / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(base64.b64decode(content))
            self.argv = [word.replace(f"{{file {n}}}", str(file)) for word in self.argv]
        self.plans: dict[str, dict[str, str]] = hello["plans"]
        threading.Thread(target=self._listen, args=(heard,), name="benchrunner-line", daemon=True).start()

    def expect(self, bench: str, out: Path) -> None:
        """Puts the run's plan where this machine's own is checked against it."""
        out.mkdir(parents=True, exist_ok=True)
        for name, text in self.plans[bench].items():
            (out / name).write_text(text, encoding="utf-8")

    def _listen(self, heard: TextIO) -> None:
        for text in heard:
            word = json.loads(text)
            if "yours" in word:
                with self._lock:
                    self._claims.pop(_key(word["of"])).set_result(word["yours"])
            elif "free" in word:
                self.on_free(_key(word["free"]))
            elif "fetched" in word:
                if word["well"]:
                    shutil.rmtree(word["fetched"], ignore_errors=True)
                self._stays |= not word["well"]
                self._kept.discard(word["fetched"])
            elif "stop" in word:
                os.kill(os.getpid(), signal.SIGINT)
            elif "over" in word:
                self.over = True
                self.on_over()
        self.gone = True
        if not self.over:  # nobody will take what is still played
            atexit._run_exitfuncs()  # containers and agents go too
            os._exit(1)

    def _leave(self) -> None:
        while self._kept and not self.gone:
            time.sleep(0.1)
        if not self._stays:
            shutil.rmtree(self.root, ignore_errors=True)

    def _say(self, **word: Any) -> None:
        with self._lock:
            _put(self._said, word)

    def claim(self, job: TrialJob) -> bool:
        """Whether this machine plays the trial. It waits while the provider takes no more."""
        with self._lock:
            answer = self._claims[job.key] = Future()
            _put(self._said, {"claim": job.key})
        while not self.over and not job.cancel.is_set():
            with contextlib.suppress(Waited):
                return answer.result(0.2)
        return False

    def refused(self, job: TrialJob) -> None:
        self._say(refused=job.key)

    def record(self, job: TrialJob, rec: Record, kept: Path) -> None:
        if keeps := kept.is_dir():
            self._kept.add(str(kept))
        self._say(record=rec.model_dump(mode="json"), of=job.key, kept=str(kept) if keeps else None)


JOINED: Line | None = None  # this process is one machine of a run


__all__ = ["HERE", "Host", "Lead", "Line"]
