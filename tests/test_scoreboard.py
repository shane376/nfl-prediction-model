import json
from scripts.scoreboard import ROOT, build


def test_portable_scoreboard():
    page = build(ROOT / "artifacts")
    data = json.JSONDecoder().raw_decode(page.split("const {games,names,fetched}=")[1])[0]
    assert len(data["games"]) == 272
    assert len(data["names"]) == 32
    for team in data["names"]:
        assert sum(team in g["teams"] for g in data["games"]) == 17
