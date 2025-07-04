import pandas as pd
import os

def fix_csv_paths(csv_file_path):
    """Fix the CSV file paths by removing the incorrect prefix"""
    
    # Read the CSV file
    df = pd.read_csv(csv_file_path)
    
    # Fix paths by removing the incorrect prefix
    path_columns = ['mixture_path', 'vocals_path', 'drums_path', 'bass_path', 'other_path']
    
    for col in path_columns:
        if col in df.columns:
            # Remove the incorrect prefix 'moisesdb23_labelnoise_v1.0\'
            df[col] = df[col].str.replace('moisesdb23_labelnoise_v1.0\\', '', regex=False)
    
    # Save the fixed CSV
    df.to_csv(csv_file_path, index=False)
    print(f"Fixed paths in {csv_file_path}")
    
    # Show a few examples of the fixed paths
    print("\nExample fixed paths:")
    for i in range(min(3, len(df))):
        print(f"Row {i+1}: {df.iloc[i]['mixture_path']}")

if __name__ == "__main__":
    # Fix both train and validation CSV files
    train_csv = "spleeter/data/train.csv"
    valid_csv = "spleeter/data/valid.csv"
    
    if os.path.exists(train_csv):
        fix_csv_paths(train_csv)
    else:
        print(f"Train CSV not found: {train_csv}")
    
    if os.path.exists(valid_csv):
        fix_csv_paths(valid_csv)
    else:
        print(f"Validation CSV not found: {valid_csv}") 