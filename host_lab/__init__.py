"""Isaac Lab port of the five G1 HoST tasks.

Import is lightweight. Call register_tasks() after launching Isaac Sim.
"""

TASKS = {
    "g1_ground": "HoST-G1-Ground-v0",
    "g1_ground_prone": "HoST-G1-Ground-Prone-v0",
    "g1_platform": "HoST-G1-Platform-v0",
    "g1_slope": "HoST-G1-Slope-v0",
    "g1_wall": "HoST-G1-Wall-v0",
}


def register_tasks():
    import gymnasium as gym

    for task, task_id in TASKS.items():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point="host_lab.env:HoSTEnv",
                disable_env_checker=True,
                kwargs={"task_name": task},
            )
