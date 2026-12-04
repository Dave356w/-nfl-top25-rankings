"""Verify a Pages-only deployment has one complete published snapshot."""
import json
import sys
from pathlib import Path


def check_snapshot(root):
    paths = [root / name for name in ("latest.json", "lineup/latest.json",
                                       "lineup/pool.json", "showdown/index.json")]
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    for game in payloads[-1]["games"]:
        name = game["file"]
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError(f"Invalid Showdown game filename: {name}")
        payload = json.loads((root / "showdown" / name).read_text(encoding="utf-8"))
        if payload["game_id"] != game["game_id"]:
            raise ValueError(f"Showdown game does not match the index: {name}")
        payloads.append(payload)
    snapshots = {payload["snapshot_id"] for payload in payloads}
    if len(snapshots) != 1 or not next(iter(snapshots)):
        raise ValueError("Published Pages files do not share one snapshot ID")
    return snapshots.pop()


if __name__ == "__main__":
    print(f"Verified Pages snapshot {check_snapshot(Path(sys.argv[1]))}")
