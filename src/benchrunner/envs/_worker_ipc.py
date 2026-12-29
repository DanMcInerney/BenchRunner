"""Stdlib-only JSON line transport shared by external simulator interpreters."""

import contextlib
import json
import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any


def serve(prepare: Callable[[], Callable[[], Any]]) -> None:
    # Redirect upstream logs before importing the simulator. Keep the original fd for framed IPC.
    ipc_out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    script_dir = Path(__file__).resolve().parent
    sys.path = [p for p in sys.path if Path(p).resolve() != script_dir]  # avoid shadowing RTB with envs/rtb.py

    def _send(payload: dict[str, Any]) -> None:
        ipc_out.write("\x02BRIPC " + json.dumps(payload, separators=(",", ":")) + "\n")

    factory = prepare()
    sessions: dict[str, Any] = {}
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                op = req.get("op")
                if op == "shutdown":
                    _send({"ok": True})
                    break
                sid = str(req.get("sid", ""))
                if op == "open":
                    sess = factory()
                    try:
                        obs = sess.reset(int(req["seed"]))
                    except BaseException:
                        sess.close()
                        raise
                    sessions[sid] = sess
                    _send({"ok": True, "obs": obs})
                elif op == "reset":
                    obs = sessions[sid].reset(int(req["seed"]))
                    _send({"ok": True, "obs": obs})
                elif op == "step":
                    obs, outcome = sessions[sid].step(str(req["choice"]))
                    _send({"ok": True, "obs": obs, "outcome": outcome})
                elif op == "metrics":
                    sess_opt = sessions.get(sid)
                    _send({"ok": True, "metrics": sess_opt.metrics() if sess_opt is not None else {}})
                elif op == "close":
                    sess_opt = sessions.pop(sid, None)
                    if sess_opt is not None:
                        sess_opt.close()
                    _send({"ok": True})
                else:
                    _send({"ok": False, "exc": "ValueError", "msg": f"unknown op {op!r}", "tb": ""})
            except Exception as exc:
                _send({"ok": False, "exc": type(exc).__name__, "msg": str(exc), "tb": traceback.format_exc()})
    finally:
        for sess in list(sessions.values()):
            with contextlib.suppress(Exception):
                sess.close()
        sessions.clear()
