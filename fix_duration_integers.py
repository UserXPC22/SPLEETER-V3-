#!/usr/bin/env python3
"""
Script to fix duration values in CSV files to ensure they are integers.
This fixes the TensorFlow error: "Expected int64 passed to parameter 'y' of op 'Sub', got 20.0 of type 'float' instead"
"""

import pandas as pd
import os

def fix_csv_durations(csv_path):
    """Fix duration values in a CSV file to be integers."""
    print(f"Processing {csv_path}...")
    
    # Read the CSV file
    df = pd.read_csv(csv_path)
    
    # Convert duration column to integer
    if 'duration' in df.columns:
        df['duration'] = df['duration'].astype(int)
        print(f"  Converted {len(df)} duration values to integers")
    
    # Save the fixed CSV
    df.to_csv(csv_path, index=False)
    print(f"  Saved fixed CSV to {csv_path}")

def main():
    """Main function to fix all CSV files."""
    csv_files = [
        'spleeter/data/train.csv',
        'spleeter/data/valid.csv'
    ]
    
    for csv_file in csv_files:
        if os.path.exists(csv_file):
            fix_csv_durations(csv_file)
        else:
            print(f"Warning: {csv_file} not found")

if __name__ == "__main__":
    main() 