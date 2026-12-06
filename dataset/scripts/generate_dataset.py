
import numpy as np
import pandas as pd
import os


# ==========================================
# CONFIGURATION
# ==========================================

NUM_TRAJECTORIES = 60
POINTS_PER_TRAJECTORY = 300
TIME_INTERVAL = 0.1

OUTPUT_PATH = "dataset/raw/uav_trajectories.csv"

np.random.seed(42)


# ==========================================
# GENERATE ONE TRAJECTORY
# ==========================================

def generate_trajectory(trajectory_id, maneuver_type):

    time = np.arange(POINTS_PER_TRAJECTORY) * TIME_INTERVAL

    # Random movement parameters
    speed = np.random.uniform(0.5, 1.5)
    amplitude = np.random.uniform(5, 12)
    altitude = np.random.uniform(10, 30)

    phase = np.random.uniform(0, 2 * np.pi)

    # Starting position
    start_x = np.random.uniform(-20, 20)
    start_y = np.random.uniform(-20, 20)
    start_z = np.random.uniform(5, 15)

    # ======================================
    # CIRCULAR MOVEMENT
    # ======================================

    if maneuver_type == "circular":

        x = start_x + amplitude * np.cos(speed * time + phase)

        y = start_y + amplitude * np.sin(speed * time + phase)

        z = start_z + 0.5 * time

    # ======================================
    # FIGURE EIGHT MOVEMENT
    # ======================================

    elif maneuver_type == "figure_eight":

        x = start_x + amplitude * np.sin(speed * time)

        y = start_y + amplitude * np.sin(2 * speed * time) / 2

        z = start_z + 2 * np.sin(speed * time)

    # ======================================
    # HELICAL MOVEMENT
    # ======================================

    elif maneuver_type == "helical":

        x = start_x + amplitude * np.cos(speed * time)

        y = start_y + amplitude * np.sin(speed * time)

        z = start_z + 0.8 * time

    # ======================================
    # AGILE NON-LINEAR MOVEMENT
    # ======================================

    elif maneuver_type == "agile":

        x = start_x + 0.8 * time + 4 * np.sin(0.8 * time + phase)

        y = start_y + 0.5 * time + 5 * np.sin(0.5 * time)

        z = start_z + 3 * np.sin(0.7 * time) + 2 * np.cos(1.2 * time)

    # Add small sensor noise
    x += np.random.normal(0, 0.03, len(time))
    y += np.random.normal(0, 0.03, len(time))
    z += np.random.normal(0, 0.03, len(time))

    # Calculate velocity using numerical differentiation
    vx = np.gradient(x, TIME_INTERVAL)
    vy = np.gradient(y, TIME_INTERVAL)
    vz = np.gradient(z, TIME_INTERVAL)

    # Create dataframe
    data = pd.DataFrame({
        "trajectory_id": trajectory_id,
        "maneuver_type": maneuver_type,
        "time": time,
        "x": x,
        "y": y,
        "z": z,
        "vx": vx,
        "vy": vy,
        "vz": vz
    })

    return data


# ==========================================
# GENERATE COMPLETE DATASET
# ==========================================

def generate_dataset():

    maneuver_types = [
        "circular",
        "figure_eight",
        "helical",
        "agile"
    ]

    all_trajectories = []

    for trajectory_id in range(NUM_TRAJECTORIES):

        maneuver_type = np.random.choice(maneuver_types)

        trajectory = generate_trajectory(
            trajectory_id,
            maneuver_type
        )

        all_trajectories.append(trajectory)

    final_dataset = pd.concat(
        all_trajectories,
        ignore_index=True
    )

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    final_dataset.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("Dataset generated successfully!")

    print("Total trajectories:", NUM_TRAJECTORIES)

    print("Total records:", len(final_dataset))

    print("\nManeuver distribution:")

    print(final_dataset.groupby("maneuver_type")["trajectory_id"].nunique())

    print("\nDataset saved at:", OUTPUT_PATH)


if __name__ == "__main__":
    generate_dataset()
