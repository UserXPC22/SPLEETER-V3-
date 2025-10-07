import pandas as pd
import os

def fix_csv_headers():
    """Fix CSV file headers to match Spleeter expectations"""
    
    # Paths to CSV files
    train_csv_path = r"C:\Users\tuf\Documents\Coding\spleeter\configs\musdb_train.csv"
    validation_csv_path = r"C:\Users\tuf\Documents\Coding\spleeter\configs\musdb_validation.csv"
    
    # Read and fix train CSV
    if os.path.exists(train_csv_path):
        print("Fixing train CSV...")
        df_train = pd.read_csv(train_csv_path)
        
        # Rename mix_path to mixture_path
        if 'mix_path' in df_train.columns:
            df_train = df_train.rename(columns={'mix_path': 'mixture_path'})
            df_train.to_csv(train_csv_path, index=False)
            print("  Renamed 'mix_path' to 'mixture_path' in train CSV")
    
    # Read and fix validation CSV
    if os.path.exists(validation_csv_path):
        print("Fixing validation CSV...")
        df_val = pd.read_csv(validation_csv_path)
        
        # Rename mix_path to mixture_path
        if 'mix_path' in df_val.columns:
            df_val = df_val.rename(columns={'mix_path': 'mixture_path'})
            df_val.to_csv(validation_csv_path, index=False)
            print("  Renamed 'mix_path' to 'mixture_path' in validation CSV")
    
    print("CSV headers fixed!")

if __name__ == "__main__":
    fix_csv_headers() 