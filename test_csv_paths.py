import pandas as pd
import os

# Test the CSV file paths from your config
train_csv_path = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\spleeter\data\train.csv"
valid_csv_path = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\spleeter\data\valid.csv"

print("Testing CSV file paths...")
print(f"Train CSV path: {train_csv_path}")
print(f"Valid CSV path: {valid_csv_path}")

# Check if files exist
print(f"\nTrain CSV exists: {os.path.exists(train_csv_path)}")
print(f"Valid CSV exists: {os.path.exists(valid_csv_path)}")

# Try to read the CSV files
try:
    train_df = pd.read_csv(train_csv_path)
    print(f"\nTrain CSV loaded successfully!")
    print(f"Train CSV shape: {train_df.shape}")
    print(f"Train CSV columns: {list(train_df.columns)}")
    print(f"First few rows of duration column: {train_df['duration'].head().tolist()}")
    print(f"Duration column dtype: {train_df['duration'].dtype}")
    
    # Check if all durations are integers
    all_integers = all(isinstance(x, int) for x in train_df['duration'])
    print(f"All durations are integers: {all_integers}")
    
except Exception as e:
    print(f"Error reading train CSV: {e}")

try:
    valid_df = pd.read_csv(valid_csv_path)
    print(f"\nValid CSV loaded successfully!")
    print(f"Valid CSV shape: {valid_df.shape}")
    print(f"Valid CSV columns: {list(valid_df.columns)}")
    
except Exception as e:
    print(f"Error reading valid CSV: {e}")

# Test with relative paths
print("\n\nTesting with relative paths...")
relative_train_path = "spleeter/data/train.csv"
relative_valid_path = "spleeter/data/valid.csv"

print(f"Relative train path exists: {os.path.exists(relative_train_path)}")
print(f"Relative valid path exists: {os.path.exists(relative_valid_path)}")

try:
    train_df_rel = pd.read_csv(relative_train_path)
    print("Relative path train CSV loaded successfully!")
except Exception as e:
    print(f"Error reading relative path train CSV: {e}") 