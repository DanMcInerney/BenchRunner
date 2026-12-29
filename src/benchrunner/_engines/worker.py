"""Standalone interpreter entrypoint. No BenchRunner imports or credentials."""

import importlib
import json
import os
import resource
import sys
import traceback
from pathlib import Path


class Cancel(BaseException):
    pass


def send(record):
    output.write(json.dumps(record, allow_nan=False) + "\n")
    output.flush()


def exchange(**record):
    send(record)
    reply = json.loads(input())
    if "cancel" in reply:
        raise Cancel
    return reply["data"]


if __name__ == "__main__":
    # Keep library stdout (including writes from compiled extensions) off the protocol pipe.
    output = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    packages, source, family = sys.argv[1:]
    sys.path[:0] = [str(Path(__file__).parent), source, packages]
    if sys.platform == "linux" and family == "tau2":
        # Bound memory for upstream's arithmetic tools independently of solver deadlines.
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        ceiling = 4 << 30
        resource.setrlimit(resource.RLIMIT_AS, (ceiling if soft == resource.RLIM_INFINITY else min(soft, ceiling), hard))
    run = importlib.import_module(f"{family}_trial").run
    for line in sys.stdin:
        try:
            state = run(json.loads(line)["data"], exchange)
            send({"done": True, "state": state})
        except Cancel:
            send({"closed": True})
        except Exception:
            send({"error": traceback.format_exc()[-2000:]})
