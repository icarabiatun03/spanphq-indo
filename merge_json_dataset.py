# ========================================================================
# MERGE ORIGINAL + AUGMENTED DATASETS (JSON)
# Menggabungkan dataset original dan augmented untuk 3 tasks
# ========================================================================

import pandas as pd
import json
import os
from pathlib import Path

print("="*80)
print("🔗 MERGE ORIGINAL + AUGMENTED DATASETS")
print("="*80)

# ========================================================================
# KONFIGURASI FILE PATHS
# ========================================================================

# Input directories
ORIGINAL_DIR = 'data/original/'
AUGMENTED_DIR = 'data/augmented/'

# Output directory
OUTPUT_DIR = 'data/processed/'

# File paths - ORIGINAL
EMOTION_ORIGINAL = f'{ORIGINAL_DIR}emotion_severity_dataset.json'
INTENT_ORIGINAL = f'{ORIGINAL_DIR}intent_dataset.json'
PHQ9_ORIGINAL = f'{ORIGINAL_DIR}phq9_indicators_dataset.json'

# File paths - AUGMENTED
EMOTION_AUGMENTED = f'{AUGMENTED_DIR}emotion_severity_dataset_augmented.json'
INTENT_AUGMENTED = f'{AUGMENTED_DIR}intent_dataset_augmented.json'
PHQ9_AUGMENTED = f'{AUGMENTED_DIR}phq9_indicators_dataset_augmented.json'

# Output files (CSV)
EMOTION_OUTPUT = f'{OUTPUT_DIR}emotion_severity_combined.csv'
INTENT_OUTPUT = f'{OUTPUT_DIR}intent_combined.csv'
PHQ9_OUTPUT = f'{OUTPUT_DIR}phq9_combined.csv'

# Unified output
UNIFIED_OUTPUT = f'{OUTPUT_DIR}unified_dataset_complete.csv'

print(f"\n📁 Configuration:")
print(f"   Original dir:  {ORIGINAL_DIR}")
print(f"   Augmented dir: {AUGMENTED_DIR}")
print(f"   Output dir:    {OUTPUT_DIR}")

# Create output directory if not exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========================================================================
# HELPER FUNCTIONS
# ========================================================================

def load_json_file(filepath):
    """Load JSON file - handles both array and single object formats"""
    print(f"\n   Loading: {filepath}")
    
    if not os.path.exists(filepath):
        print(f"   ⚠️  File not found: {filepath}")
        return None
    
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Convert to list if single object
    if isinstance(data, dict):
        data = [data]
    
    print(f"   ✅ Loaded: {len(data)} samples")
    return data

def deduplicate_texts(df, text_column='text'):
    """Remove duplicate texts, keeping first occurrence"""
    original_len = len(df)
    df_dedup = df.drop_duplicates(subset=[text_column], keep='first').copy()
    removed = original_len - len(df_dedup)
    
    if removed > 0:
        print(f"   🗑️  Removed {removed} duplicates")
    
    return df_dedup

# ========================================================================
# STEP 1: MERGE EMOTION-SEVERITY DATASET
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 1: MERGING EMOTION-SEVERITY DATASET")
print(f"{'='*80}")

# Load original
emotion_orig_data = load_json_file(EMOTION_ORIGINAL)

# Load augmented
emotion_aug_data = load_json_file(EMOTION_AUGMENTED)

# Convert to DataFrames
if emotion_orig_data:
    emotion_orig_df = pd.DataFrame(emotion_orig_data)
    emotion_orig_df['source'] = 'original'
    print(f"\n   Original: {len(emotion_orig_df)} samples")
else:
    emotion_orig_df = pd.DataFrame()
    print(f"\n   ⚠️  No original data")

if emotion_aug_data:
    emotion_aug_df = pd.DataFrame(emotion_aug_data)
    emotion_aug_df['source'] = 'augmented'
    print(f"   Augmented: {len(emotion_aug_df)} samples")
else:
    emotion_aug_df = pd.DataFrame()
    print(f"   ⚠️  No augmented data")

# Combine
emotion_combined = pd.concat([emotion_orig_df, emotion_aug_df], ignore_index=True)

# Deduplicate
emotion_combined = deduplicate_texts(emotion_combined)

# Standardize column names
if 'text' in emotion_combined.columns:
    emotion_combined = emotion_combined.rename(columns={'text': 'text'})

# Ensure required columns exist
required_cols = ['text', 'emotion', 'severity']
for col in required_cols:
    if col not in emotion_combined.columns:
        print(f"   ⚠️  Warning: Column '{col}' not found, adding empty column")
        emotion_combined[col] = ''

# Reorder columns
emotion_combined = emotion_combined[['text', 'emotion', 'severity', 'source']]

# Save
emotion_combined.to_csv(EMOTION_OUTPUT, index=False, encoding='utf-8')

print(f"\n✅ Emotion-Severity Combined:")
print(f"   Total: {len(emotion_combined)} unique samples")
print(f"   Saved: {EMOTION_OUTPUT}")

# Show distribution
if len(emotion_combined) > 0:
    print(f"\n   Distribution by emotion:")
    for emotion, count in emotion_combined['emotion'].value_counts().head(10).items():
        print(f"      {emotion:15s}: {count:4d}")
    
    print(f"\n   Distribution by severity:")
    for severity, count in emotion_combined['severity'].value_counts().items():
        print(f"      {severity:10s}: {count:4d}")
    
    print(f"\n   Distribution by source:")
    for source, count in emotion_combined['source'].value_counts().items():
        print(f"      {source:10s}: {count:4d}")

# ========================================================================
# STEP 2: MERGE INTENT DATASET
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 2: MERGING INTENT DATASET")
print(f"{'='*80}")

# Load original
intent_orig_data = load_json_file(INTENT_ORIGINAL)

# Load augmented
intent_aug_data = load_json_file(INTENT_AUGMENTED)

# Convert to DataFrames
if intent_orig_data:
    intent_orig_df = pd.DataFrame(intent_orig_data)
    intent_orig_df['source'] = 'original'
    print(f"\n   Original: {len(intent_orig_df)} samples")
else:
    intent_orig_df = pd.DataFrame()
    print(f"\n   ⚠️  No original data")

if intent_aug_data:
    intent_aug_df = pd.DataFrame(intent_aug_data)
    intent_aug_df['source'] = 'augmented'
    print(f"   Augmented: {len(intent_aug_df)} samples")
else:
    intent_aug_df = pd.DataFrame()
    print(f"   ⚠️  No augmented data")

# Combine
intent_combined = pd.concat([intent_orig_df, intent_aug_df], ignore_index=True)

# Deduplicate
intent_combined = deduplicate_texts(intent_combined)

# Ensure required columns
required_cols = ['text', 'intent']
for col in required_cols:
    if col not in intent_combined.columns:
        print(f"   ⚠️  Warning: Column '{col}' not found, adding empty column")
        intent_combined[col] = ''

# Reorder columns
intent_combined = intent_combined[['text', 'intent', 'source']]

# Save
intent_combined.to_csv(INTENT_OUTPUT, index=False, encoding='utf-8')

print(f"\n✅ Intent Combined:")
print(f"   Total: {len(intent_combined)} unique samples")
print(f"   Saved: {INTENT_OUTPUT}")

# Show distribution
if len(intent_combined) > 0:
    print(f"\n   Distribution by intent:")
    for intent, count in intent_combined['intent'].value_counts().items():
        print(f"      {intent:15s}: {count:4d}")
    
    print(f"\n   Distribution by source:")
    for source, count in intent_combined['source'].value_counts().items():
        print(f"      {source:10s}: {count:4d}")

# ========================================================================
# STEP 3: MERGE PHQ-9 DATASET
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 3: MERGING PHQ-9 DATASET")
print(f"{'='*80}")

# Load original
phq9_orig_data = load_json_file(PHQ9_ORIGINAL)

# Load augmented
phq9_aug_data = load_json_file(PHQ9_AUGMENTED)

# Convert to DataFrames
if phq9_orig_data:
    phq9_orig_df = pd.DataFrame(phq9_orig_data)
    phq9_orig_df['source'] = 'original'
    print(f"\n   Original: {len(phq9_orig_df)} samples")
else:
    phq9_orig_df = pd.DataFrame()
    print(f"\n   ⚠️  No original data")

if phq9_aug_data:
    phq9_aug_df = pd.DataFrame(phq9_aug_data)
    phq9_aug_df['source'] = 'augmented'
    print(f"   Augmented: {len(phq9_aug_df)} samples")
else:
    phq9_aug_df = pd.DataFrame()
    print(f"   ⚠️  No augmented data")

# Combine
phq9_combined = pd.concat([phq9_orig_df, phq9_aug_df], ignore_index=True)

# Deduplicate
phq9_combined = deduplicate_texts(phq9_combined)

# Ensure required columns
# Note: PHQ-9 might have 'phq9_indicator' or 'phq9' column
if 'phq9_indicator' in phq9_combined.columns:
    phq9_combined = phq9_combined.rename(columns={'phq9_indicator': 'phq9'})
elif 'phq9' not in phq9_combined.columns:
    print(f"   ⚠️  Warning: No PHQ-9 label column found")
    phq9_combined['phq9'] = ''

# Keep or drop description column
if 'description' in phq9_combined.columns:
    phq9_combined = phq9_combined[['text', 'phq9', 'description', 'source']]
else:
    phq9_combined = phq9_combined[['text', 'phq9', 'source']]

# Save
phq9_combined.to_csv(PHQ9_OUTPUT, index=False, encoding='utf-8')

print(f"\n✅ PHQ-9 Combined:")
print(f"   Total: {len(phq9_combined)} unique samples")
print(f"   Saved: {PHQ9_OUTPUT}")

# Show distribution
if len(phq9_combined) > 0:
    print(f"\n   Distribution by PHQ-9:")
    for phq9, count in phq9_combined['phq9'].value_counts().head(10).items():
        print(f"      {phq9:10s}: {count:4d}")
    
    print(f"\n   Distribution by source:")
    for source, count in phq9_combined['source'].value_counts().items():
        print(f"      {source:10s}: {count:4d}")

# ========================================================================
# STEP 4: CREATE UNIFIED DATASET (OPTIONAL)
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 4: CREATING UNIFIED DATASET (OPTIONAL)")
print(f"{'='*80}")

print(f"\n💡 Do you want to create a unified dataset?")
print(f"   This will merge all 3 datasets into 1 file with all columns.")
print(f"   Note: Most texts will have missing values for some tasks.")

# For now, we'll create it - you can skip if not needed
create_unified = True  # Set to False to skip

if create_unified:
    print(f"\n   Creating unified dataset...")
    
    # Start with emotion dataset
    unified = emotion_combined[['text', 'emotion', 'severity', 'source']].copy()
    unified['dataset_origin'] = 'emotion'
    
    # Add intent dataset
    intent_to_add = intent_combined[['text', 'intent', 'source']].copy()
    intent_to_add['dataset_origin'] = 'intent'
    
    # Merge
    unified = pd.merge(
        unified, 
        intent_to_add, 
        on=['text', 'source'], 
        how='outer',
        suffixes=('', '_intent')
    )
    
    # Update dataset_origin
    unified['dataset_origin'] = unified['dataset_origin'].fillna(
        unified['dataset_origin_intent']
    )
    unified = unified.drop('dataset_origin_intent', axis=1)
    
    # Add PHQ-9 dataset
    phq9_to_add = phq9_combined[['text', 'phq9', 'source']].copy()
    phq9_to_add['dataset_origin'] = 'phq9'
    
    # Merge
    unified = pd.merge(
        unified,
        phq9_to_add,
        on=['text', 'source'],
        how='outer',
        suffixes=('', '_phq9')
    )
    
    # Update dataset_origin
    unified['dataset_origin'] = unified['dataset_origin'].fillna(
        unified['dataset_origin_phq9']
    )
    unified = unified.drop('dataset_origin_phq9', axis=1)
    
    # Deduplicate again (just in case)
    unified = deduplicate_texts(unified)
    
    # Reorder columns
    column_order = ['text', 'intent', 'emotion', 'severity', 'phq9', 'source', 'dataset_origin']
    unified = unified[[col for col in column_order if col in unified.columns]]
    
    # Save
    unified.to_csv(UNIFIED_OUTPUT, index=False, encoding='utf-8')
    
    print(f"\n✅ Unified Dataset Created:")
    print(f"   Total unique texts: {len(unified):,}")
    print(f"   Saved: {UNIFIED_OUTPUT}")
    
    # Statistics
    print(f"\n   Label completeness:")
    for col in ['intent', 'emotion', 'severity', 'phq9']:
        if col in unified.columns:
            filled = unified[col].notna().sum()
            pct = filled / len(unified) * 100
            print(f"      {col:10s}: {filled:4d} / {len(unified):4d} ({pct:5.1f}%)")
    
    print(f"\n   By dataset origin:")
    for origin, count in unified['dataset_origin'].value_counts().items():
        pct = count / len(unified) * 100
        print(f"      {origin:10s}: {count:4d} ({pct:5.1f}%)")
    
    print(f"\n   By source:")
    for source, count in unified['source'].value_counts().items():
        pct = count / len(unified) * 100
        print(f"      {source:10s}: {count:4d} ({pct:5.1f}%)")

else:
    print(f"\n   Skipped unified dataset creation.")

# ========================================================================
# STEP 5: SUMMARY
# ========================================================================

print(f"\n{'='*80}")
print(f"📊 FINAL SUMMARY")
print(f"{'='*80}")

print(f"\n📈 Individual Datasets:")
print(f"   Emotion-Severity: {len(emotion_combined):4d} samples → {EMOTION_OUTPUT}")
print(f"   Intent:           {len(intent_combined):4d} samples → {INTENT_OUTPUT}")
print(f"   PHQ-9:            {len(phq9_combined):4d} samples → {PHQ9_OUTPUT}")

if create_unified:
    print(f"\n📦 Unified Dataset:")
    print(f"   Total texts:      {len(unified):4d} samples → {UNIFIED_OUTPUT}")

total_samples = len(emotion_combined) + len(intent_combined) + len(phq9_combined)
print(f"\n📊 Grand Total: {total_samples:,} samples across all datasets")

print(f"\n💡 NEXT STEPS:")
print(f"   1. Review generated CSV files in: {OUTPUT_DIR}")
print(f"   2. Decide validation strategy:")
print(f"      Option A: Validate each dataset separately")
print(f"      Option B: Validate unified dataset")
print(f"   3. Run: python create_validation_samples.py")

print(f"\n{'='*80}")
print(f"✅ MERGE COMPLETE!")
print(f"{'='*80}")