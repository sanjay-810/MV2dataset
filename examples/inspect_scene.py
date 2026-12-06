"""Print the cameras of one task and the geometry of the cross-platform targets.
    python examples/inspect_scene.py DATA seq1 C2S
"""
import sys
import numpy as np
from mv2bench import Scene

data, scene, d = sys.argv[1], sys.argv[2], sys.argv[3]
sc = Scene(data, scene)
task = sc.task(d)
print(f"{scene} {d}: {len(task.train)} training views, {len(task.targets)} targets "
      f"({len(task.scored_targets)} scored), metres_per_unit={sc.metres_per_unit:.2f}")
tc = np.array([c.c2w[:3, 3] for c in task.train])
print(f"training trajectory length {np.linalg.norm(np.diff(tc, axis=0), axis=1).sum():.1f} m")
for t in task.targets[:5]:
    near = task.context(t, k=1)[0]
    dist = np.linalg.norm(near.c2w[:3, 3] - t.c2w[:3, 3])
    ang = np.degrees(np.arccos(np.clip(near.c2w[:3, 2] @ t.c2w[:3, 2], -1, 1)))
    print(f"target {t.name} [{task.target_status[t.frame_id]}]: nearest training view {near.name}, "
          f"{dist:.1f} m away, viewing directions differ by {ang:.1f} deg")
