"""CPU smoke check for the Direct training worker using its frozen verifier Python."""
import argparse
import json
from pathlib import Path
import sys
import tempfile


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from direct_verl import gol_guard, reward


SAMPLE = "reasoning_gym/5b40e9b78069b07d9ce7cab04d95fda0e5b80a83c0b48cb9a3d3a20d892f00eb"


def check(manifest):
    data, = json.loads(manifest.read_text())["data"]["train"]
    row = next(r for r in reward._rows(data) if r["sample_id"] == SAMPLE)
    truth = json.loads(row["verifier_json"])
    if not (row["mopd_split"] == "train" and row["domain"] == "logic_algorithmic"
            and row["source"] == truth["source"] == "reasoning_gym"
            and truth["metadata"]["source_dataset"] == "game_of_life" and "rg_entry_json" not in truth):
        raise RuntimeError("Expected the original Game of Life training example")
    grid = json.loads(truth["answer"])
    cells = sum(map(len, grid))
    if len(grid) < 2 or not grid[0] or not grid[1]:
        raise RuntimeError("Expected at least two nonempty rows")
    partial = (cells - len(grid[1])) / cells
    cases = [
        ("correct", grid, 1.0, False),
        ("object", {}, 0.0, True),
        ("missing", [grid[0], [], *grid[2:]], partial, False),
        ("object_row", [grid[0], {}, *grid[2:]], partial, True),
        ("correct_again", grid, 1.0, False),
    ]
    requests = []
    for uid, answer, _, _ in cases:
        raw = "<answer>" + json.dumps(answer) + "</answer><|im_end|>"
        key = dict(step=0, uid=uid, sample_id=SAMPLE, domain=row["domain"], source=row["source"])
        info = dict(split="train", domain=row["domain"], source=row["source"], sample_id=SAMPLE,
                    raw_completion=raw)
        requests.append(dict(key=key, extra_info=info, ground_truth=row["verifier_json"]))
    with tempfile.TemporaryDirectory(prefix="direct-gol-") as temp:
        rows = reward._score(requests, manifest, Path(temp) / "math_diagnostics", workers=1)
    result = {}
    for (uid, _, expected, recovered), record in zip(cases, rows, strict=True):
        if (record["uid"] != uid or record["score"] != expected or record["parse_error"]
                or not record["resolved"] or ("gol_recovery" in record) != recovered):
            raise RuntimeError(f"Unexpected training verifier output: {record}")
        result[uid] = record["score"]
    return dict(status="PASS", policy=gol_guard.POLICY, source_sha256=gol_guard.SOURCE_SHA,
                sample_id=SAMPLE, scores=result, recoveries=sum("gol_recovery" in r for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    print(json.dumps(check(parser.parse_args().manifest.resolve())))
