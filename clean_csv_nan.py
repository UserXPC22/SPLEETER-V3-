import pandas as pd
import numpy as np

def clean_csv_nan(csv_file_path):
    """Remove rows with NaN values in CSV files"""
    
    # Read the CSV file
    df = pd.read_csv(csv_file_path)
    
    # Remove rows where any of the path columns contain NaN values
    path_columns = ['mixture_path', 'vocals_path', 'drums_path', 'bass_path', 'other_path']
    
    # Keep only rows where all path columns have valid values (not NaN)
    df_clean = df.dropna(subset=path_columns)
    
    # Save the cleaned CSV file
    df_clean.to_csv(csv_file_path, index=False)
    print(f"Cleaned {csv_file_path}")
    print(f"Removed {len(df) - len(df_clean)} rows with NaN values")
    print(f"Remaining rows: {len(df_clean)}")

if __name__ == "__main__":
    # Clean both CSV files
    clean_csv_nan("spleeter/data/train.csv")
    clean_csv_nan("spleeter/data/valid.csv") 