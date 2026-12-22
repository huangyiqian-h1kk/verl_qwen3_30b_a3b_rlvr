"""Isolated Direct training workaround for missing cells in Game of Life."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


SOURCE_SHA = "0cd5e37e542f2e956efcefb898ec84f4a1d34d44ba4b039e145fcb457e907f20"
POLICY = "direct-gol-missing-2d-cells-v1"


@lru_cache(maxsize=1)
def _pinned_code():
    from reasoning_gym.algorithmic.game_of_life import GameOfLifeDataset

    code = GameOfLifeDataset.score_answer.__code__
    if hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest() != SOURCE_SHA:
        raise RuntimeError("Unrecognized Game of Life scorer")
    return code


class Guard:
    """Install only in the sequential scoring subprocess. Leave the library intact."""
    def __init__(self):
        self.installed = False
        self.recovered = False

    def prepare(self, verifier, info, truth):
        self.recovered = False
        if self.installed or info.get("source") != "reasoning_gym":
            return
        payload = json.loads(truth)
        if (payload.get("metadata", {}).get("source_dataset") != "game_of_life"
                or "rg_entry_json" in payload):
            return
        code = _pinned_code()
        lookup = verifier.reasoning_dataset

        def route(task):
            scorer = lookup(task)
            if task != "game_of_life":
                return scorer

            def score(*, answer, entry):
                try:
                    return scorer(answer=answer, entry=entry)
                except KeyError as error:
                    # Only the pinned 2-D ans_arr[i][j] access may be retried.
                    frame = error.__traceback__
                    while frame.tb_next is not None:
                        frame = frame.tb_next
                    if frame.tb_frame.f_code is not code or frame.tb_lineno != 135:
                        raise
                    grid = json.loads(answer)
                    if isinstance(grid, dict):
                        grid = []
                    elif isinstance(grid, list) and any(isinstance(row, dict) for row in grid):
                        grid = [[] if isinstance(row, dict) else row for row in grid]
                    else:
                        raise
                    # Missing rows already receive zero cell credit in the frozen
                    # scorer. Retain all other rows and the original denominator.
                    value = scorer(answer=json.dumps(grid), entry=entry)
                    self.recovered = True
                    return value

            return score

        verifier.reasoning_dataset = route
        self.installed = True
