"""Live WorkBench tools and mutable tables. Scoring replays remain independent."""

from pathlib import Path

from src.tools import state
from src.tools.toolkits import all_tools


def run(config, exchange):
    for key, filename in state._CSV_PATHS.items():
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config["tables"][key], encoding="utf-8")
    state._pristine = None
    state.reset_state()
    tools = {t.name: t for t in all_tools}
    if set(tools) != set(config["names"]):
        raise ValueError("WorkBench action schema disagrees with upstream")
    reply = {}
    while True:
        call = exchange(done=False, state=reply)
        name, args = call["name"], call["args"]
        if name not in tools:
            reply = {"text": f"Tool '{name}' not found. Available tools: {', '.join(config['names'])}"}
            continue
        try:
            reply = {"text": str(tools[name](**args))}
        except Exception as exc:
            # inference._run_single_task discards the call list for a tool exception.
            return {"agent_error": str(exc)}
