"""ALFWorld's evaluation configuration, with the caller selecting the one game."""

import json
from functools import lru_cache
from pathlib import Path

from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv

_GAME = Path("game.tw-pddl").resolve()


class SelectedGame(AlfredTWEnv):
    def collect_game_files(self, verbose=False):
        self.game_files = [str(_GAME)]
        self.num_games = 1


@lru_cache(maxsize=1)
def _engine(max_steps):
    # Keep the Gym registration and Fast Downward library alive. Each reset
    # reloads the staged file and constructs a fresh planning state.
    config = {
        "env": {"domain_randomization": False, "goal_desc_human_anns_prob": 0, "expert_type": "planner"},
        "general": {"training_method": "dagger"},
        "dagger": {"training": {"max_nb_steps_per_episode": max_steps}},
    }
    return SelectedGame(config, train_eval="eval_in_distribution").init_env(batch_size=1)


def run(config, exchange):
    _GAME.write_text(json.dumps(config["game"]))
    env = _engine(config["max_steps"])
    obs, infos = env.reset()
    done = False
    while True:
        result = dict(text=obs[0], commands=infos["admissible_commands"][0], won=bool(infos["won"][0]), done=done)
        if done:
            return result
        command = exchange(done=False, state=result)
        obs, _, dones, infos = env.step([command])
        done = bool(dones[0])
