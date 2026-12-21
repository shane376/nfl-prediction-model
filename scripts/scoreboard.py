"""Build a portable scoreboard from evaluated artifacts. Run from repo root."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from src.teams import NAMES

ROOT = Path(__file__).resolve().parents[1]


def build(store):
    def read(name):
        return json.loads((store / (name + ".json")).read_text(encoding="utf8"))

    picks = {p["game_id"]: p for p in read("live-results") if not p["integrity_error"]
             and p["result"] in ("correct", "incorrect", "pending", "tie")}
    games = []
    with (store / "games.csv").open(encoding="utf8") as file:
        for g in csv.DictReader(file):
            if g["season"] != "2026" or g["game_type"] != "REG":
                continue
            p = picks.get(g["game_id"], {})
            teams = [g["away_team"], g["home_team"]]
            if any(t not in NAMES for t in teams) or p.get("predicted_winner") not in [None, *teams]:
                raise ValueError("Unknown team")
            if p and teams != [p["away_team"], p["home_team"]]:
                raise ValueError(g["game_id"])
            scores = [int(float(g[k])) if g[k] else None for k in ("away_score", "home_score")]
            games.append(dict(w=int(g["week"]), date=g["gameday"], time=g["gametime"],
                              teams=teams, scores=scores, pick=p.get("predicted_winner"),
                              prob=p.get("home_probability"), result=p.get("result")))
    counts = Counter(g["result"] for g in games)
    metrics = read("live-metrics")
    if len(games) != 272 or any(counts[k] != metrics[k] for k in ("correct", "incorrect")):
        raise ValueError("Incomplete schedule or inconsistent grading")
    data = dict(games=games, names=NAMES, fetched=read("source")["fetched_at"])
    template = (ROOT / "dashboard/board.html").read_text(encoding="utf8")
    return template.replace("/*DATA*/", json.dumps(data, allow_nan=False).replace("<", r"\u003c"))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(build(ROOT / "artifacts"), encoding="utf8")
