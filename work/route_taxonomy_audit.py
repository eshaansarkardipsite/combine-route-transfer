"""Audit Combine drill and NFL play route labels before applying route mappings.

Run against the official competition data. Outputs aggregate counts only.
"""
from pathlib import Path
import pandas as pd

D = Path("work/data/raw/nfl-big-data-bowl-2027")
O = Path("work/research")
O.mkdir(parents=True, exist_ok=True)

players = pd.read_csv(D / "players.csv")
wr_ids = set(players.loc[players.nfl_position.eq("WR"), "nfl_id"])

tracking = pd.read_csv(
    D / "combine_tracking.csv",
    usecols=["nfl_id", "entity_type", "event_id", "attempt", "drill_name"],
)
tracking = tracking[
    tracking.entity_type.eq("PLAYER")
    & tracking.nfl_id.isin(wr_ids)
]
combine = (
    tracking.groupby("drill_name")
    .agg(
        tracking_rows=("nfl_id", "size"),
        players=("nfl_id", "nunique"),
        attempts=("event_id", "count"),
    )
    .reset_index()
    .sort_values("drill_name")
)
combine.to_csv(O / "route_taxonomy_combine_counts.csv", index=False)

cols = ["nfl_id", "route_ran"]
parts = []
for chunk in pd.read_csv(D / "player_play.csv", usecols=cols, chunksize=150000):
    parts.append(chunk[chunk.nfl_id.isin(wr_ids)])
plays = pd.concat(parts, ignore_index=True)
game = (
    plays.groupby("route_ran")
    .agg(
        player_play_rows=("nfl_id", "size"),
        players=("nfl_id", "nunique"),
    )
    .reset_index()
    .sort_values("route_ran")
)
game.to_csv(O / "route_taxonomy_game_counts.csv", index=False)

print("Combine WR drill labels:")
print(combine.to_string(index=False))
print("\\nNFL WR player-play route labels:")
print(game.to_string(index=False))
print("\\nAggregate audit files written to", O)
