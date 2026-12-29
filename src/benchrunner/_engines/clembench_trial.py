"""clemcore's step API with a solver-supplied describer and a proxied guesser."""

import json
from pathlib import Path
from unittest.mock import patch

import nltk
from clemcore.backends import CustomResponseModel
from clemcore.clemgame import GameSpec
from clemcore.clemgame.recorder import GameInteractionsRecorder


def run(config, exchange):
    # master.py downloads the corpus at import. Use the pinned corpus from this instance.
    root = Path("nltk_data").resolve()
    corpus = root / "corpora/stopwords/english"
    corpus.parent.mkdir(parents=True, exist_ok=True)
    corpus.write_text("\n".join(config["stopwords"]))
    nltk.data.path[:] = [str(root)]
    with patch.object(nltk, "download", return_value=True):
        from taboo import master

    folder = Path(master.__file__).parent
    spec = GameSpec(game_path=str(folder), **json.loads((folder / "clemgame.json").read_text()))
    game = master.Taboo(spec, config, [CustomResponseModel()])
    recorder = GameInteractionsRecorder("taboo", "benchrunner", 0, ".", {})
    game.register(recorder)
    game.setup(target_word=config["target_word"], related_word=config["related_words"])
    game.before_game()
    with patch.object(master, "EN_STOPWORDS", config["stopwords"]):
        while True:
            player = game.current_player
            history = player.perceive_context(game.get_context_for(player), log_event=False)
            if player is game.guesser:
                response = exchange(request=history)
            else:
                response = exchange(done=False, state={"context": history[-1]["content"]})
            player.perceive_response(response, log_event=False)
            done, _ = game.step(response)
            if done:
                responses = [
                    event["action"]["content"]
                    for turn in recorder.interactions["turns"]
                    for event in turn
                    if event["action"]["type"] == "get message"
                ]
                return {"finished": recorder.interactions["meta"]["completed"], "responses": responses}
