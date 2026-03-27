import pandas as pd
import os

# Path to the real dataset (in the same directory as this script)
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "projectile_motion_dataset.csv")

def load_projectile_dataset():
    """
    Loads the real projectile motion dataset from the CSV file.
    Columns: velocity, angle, mass, gravity, range
    Returns a cleaned pandas DataFrame.
    """
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset file not found at: {DATASET_PATH}\n"
            "Please make sure 'projectile_motion_dataset.csv' is in the same folder as this script."
        )

    df = pd.read_csv(DATASET_PATH)

    # Validate required columns
    required_cols = {'velocity', 'angle', 'mass', 'gravity', 'range'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Drop rows with missing values
    df = df.dropna()

    # Drop rows where range is negative (bad data)
    df = df[df['range'] >= 0].reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = load_projectile_dataset()
    print(f"Dataset loaded successfully! Shape: {df.shape}")
    print(df.head())
    print("\nColumn Stats:")
    print(df.describe())
