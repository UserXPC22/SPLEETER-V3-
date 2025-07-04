import pandas as pd
import os

def analyze_csv_datasets(csv_path):
    """Analyze the datasets in a CSV file"""
    df = pd.read_csv(csv_path)
    
    print(f"Analyzing {csv_path}")
    print(f"Total entries: {len(df)}")
    print("=" * 60)
    
    # Count entries from each dataset
    musdb_count = 0
    moises_count = 0
    musdb_files = []
    moises_files = []
    
    for idx, row in df.iterrows():
        mixture_path = str(row['mixture_path'])
        
        if 'MUSDB18HQ' in mixture_path:
            musdb_count += 1
            musdb_files.append(os.path.basename(os.path.dirname(mixture_path)))
        elif 'moisesdb23_labelnoise_v1.0' in mixture_path:
            moises_count += 1
            moises_files.append(os.path.basename(os.path.dirname(mixture_path)))
        else:
            print(f"Unknown dataset path: {mixture_path}")
    
    print(f"MUSDB18HQ entries: {musdb_count}")
    print(f"moisesdb23_labelnoise_v1.0 entries: {moises_count}")
    print(f"Ratio (MUSDB:Moises): {musdb_count}:{moises_count} ({musdb_count/moises_count:.2f}:1)")
    print(f"Percentage MUSDB: {musdb_count/len(df)*100:.1f}%")
    print(f"Percentage Moises: {moises_count/len(df)*100:.1f}%")
    
    print("\nMUSDB18HQ songs:")
    for song in sorted(set(musdb_files)):
        print(f"  - {song}")
    
    print(f"\nTotal unique MUSDB18HQ songs: {len(set(musdb_files))}")
    print(f"Total unique Moises songs: {len(set(moises_files))}")
      
    return {
        'total': len(df),
        'musdb_count': musdb_count,
        'moises_count': moises_count,
        'musdb_files': musdb_files,
        'moises_files': moises_files
    }

if __name__ == "__main__":
    csv_files = [
        "spleeter/data/train.csv",
        "spleeter/data/valid.csv"
    ]
    
    for csv_file in csv_files:
        if os.path.exists(csv_file):
            print(f"\n{'='*80}")
            analyze_csv_datasets(csv_file)
        else:
            print(f"CSV file not found: {csv_file}")
    
    print(f"\n{'='*80}")
    print("SUMMARY")
    print("="*80)
    
    # Overall summary
    train_data = analyze_csv_datasets("spleeter/data/train.csv") if os.path.exists("spleeter/data/train.csv") else None
    valid_data = analyze_csv_datasets("spleeter/data/valid.csv") if os.path.exists("spleeter/data/valid.csv") else None
    
    if train_data and valid_data:
        total_musdb = train_data['musdb_count'] + valid_data['musdb_count']
        total_moises = train_data['moises_count'] + valid_data['moises_count']
        total = total_musdb + total_moises
        
        print(f"TOTAL ACROSS BOTH CSV FILES:")
        print(f"Total entries: {total}")
        print(f"MUSDB18HQ: {total_musdb} ({total_musdb/total*100:.1f}%)")
        print(f"moisesdb23_labelnoise_v1.0: {total_moises} ({total_moises/total*100:.1f}%)")
        print(f"Ratio: {total_musdb}:{total_moises} ({total_musdb/total_moises:.2f}:1)") 