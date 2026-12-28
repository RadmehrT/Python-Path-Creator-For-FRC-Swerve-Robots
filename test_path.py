import math

from generate_input_from_csv import build_config_from_csv
from main import generate_trajectories_from_config, stitch_trajectories_to_waypoints
from TrajectoryGeneration import TrajectoryGeneration

config = build_config_from_csv("input/Math IA Waypoints list - Sheet1.csv")
raw = generate_trajectories_from_config(config)[0]["trajectories"]

for traj, stitched in zip(raw, stitch_trajectories_to_waypoints(raw)):
    s, e, poses = traj["start"], traj["end"], traj["poses"]
    p0, p2 = (s["x"], s["y"]), (e["x"], e["y"])

    # The curve must pass through its waypoints, in travel order, before stitching
    assert math.dist((poses[0]["x"], poses[0]["y"]), p0) < 1e-9
    assert math.dist((poses[-1]["x"], poses[-1]["y"]), p2) < 1e-9

    tg = TrajectoryGeneration(p0, p2, traj["curveIntensity"])
    assert math.dist(tg.calculate_p4(0), tg.calculate_p1(tg.b)) < 1e-9

    for path in (poses, stitched["poses"]):
        assert path[0]["heading"] == s["heading"]
        assert path[-1]["heading"] == e["heading"]

print("ok")
