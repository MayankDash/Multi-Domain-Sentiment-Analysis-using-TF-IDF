#!/usr/bin/env python3
"""
Data Quality Audit & Merged Dataset Generation
Runs in isolated venv environment
"""
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from backend.app.datasets import build_merged_dataset, dataset_quality_report, save_processed_dataset

def main():
    try:
        print("=" * 70)
        print("BUILDING MERGED DATASET FROM ALL THREE SOURCES")
        print("=" * 70)
        merged_df = build_merged_dataset()
        print(f"\n✅ Merged dataset created: {len(merged_df)} total rows")
        
        print("\n" + "=" * 70)
        print("GENERATING QUALITY REPORT")
        print("=" * 70)
        quality = dataset_quality_report(merged_df)
        
        print(f"\n📊 DATASET QUALITY METRICS:")
        print(f"   Total Rows: {quality['rowCount']}")
        print(f"   Unique Reviews: {quality['uniqueRowCount']}")
        print(f"   Empty Text Entries: {quality['emptyTextCount']}")
        print(f"   Duplicates: {quality['duplicateCount']}")
        print(f"   Avg Text Length: {quality['avgTextLength']:.1f} chars")
        print(f"   Min/Max Text: {quality['minTextLength']}/{quality['maxTextLength']} chars")
        
        print(f"\n😊 SENTIMENT DISTRIBUTION:")
        for sentiment, count in sorted(quality['sentimentDistribution'].items()):
            pct = (count / quality['rowCount'] * 100)
            bar = "█" * int(pct / 2)
            print(f"   {sentiment:10s}: {count:6d} ({pct:5.1f}%) {bar}")
        
        print(f"\n📁 SOURCE DISTRIBUTION:")
        for source, count in sorted(quality['sourceDistribution'].items()):
            pct = (count / quality['rowCount'] * 100)
            bar = "█" * int(pct / 2)
            print(f"   {source:10s}: {count:6d} ({pct:5.1f}%) {bar}")
        
        print("\n" + "=" * 70)
        print("SAVING PROCESSED DATASET")
        print("=" * 70)
        out_path = save_processed_dataset(merged_df)
        print(f"✅ Merged dataset saved to: {out_path}")
        
        # Show sample
        print(f"\n📋 SAMPLE (first 3 rows):")
        print(merged_df.head(3).to_string())
        
        print("\n" + "=" * 70)
        print("✨ SUCCESS - Data pipeline complete!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
