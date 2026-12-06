
import pandas as pd

DATA_PATH = "dataset/raw/uav_trajectories.csv"

data = pd.read_csv(DATA_PATH)

print("\nFirst 5 records:")
print(data.head())

print("\nDataset information:")
print(data.info())

print("\nStatistical summary:")
print(data.describe())

print("\nMissing values:")
print(data.isnull().sum())

print("\nUnique maneuvers:")
print(data["maneuver_type"].value_counts())

print("\nNumber of trajectories:")
print(data["trajectory_id"].nunique())
