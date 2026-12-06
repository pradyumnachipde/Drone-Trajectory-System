
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "dataset/raw/uav_trajectories.csv"

data = pd.read_csv(DATA_PATH)

maneuver_types = data["maneuver_type"].unique()

fig = plt.figure(figsize=(12, 9))

for index, maneuver in enumerate(maneuver_types):

    ax = fig.add_subplot(2, 2, index + 1, projection="3d")

    selected_data = data[
        data["maneuver_type"] == maneuver
    ]

    # Select one trajectory of this maneuver
    trajectory_id = selected_data["trajectory_id"].iloc[0]

    trajectory = selected_data[
        selected_data["trajectory_id"] == trajectory_id
    ]

    ax.plot(
        trajectory["x"],
        trajectory["y"],
        trajectory["z"],
        linewidth=2
    )

    ax.set_title(maneuver.replace("_", " ").title())

    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.set_zlabel("Z Position")

fig.suptitle("3D UAV Flight Trajectories", fontsize=16)

plt.tight_layout()

plt.show()
