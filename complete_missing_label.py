# ========================================================================
# COMPLETE MISSING LABELS - IMPROVED & CLEANED
# Same clinical accuracy, clean output structure
# ========================================================================

import pandas as pd
import numpy as np
import re

print("="*80)
print("🔧 COMPLETE MISSING LABELS (IMPROVED & CLEANED)")
print("="*80)

# ========================================================================
# CONFIGURATION
# ========================================================================

INPUT_FILE = 'data/processed/unified_dataset_fix.csv'
OUTPUT_FILE = 'data/processed/unified_dataset_completed.csv'

print(f"\n📁 Input:  {INPUT_FILE}")
print(f"\n📁 Output: {OUTPUT_FILE}")

# ========================================================================
# CLINICAL KEYWORD DICTIONARIES
# ========================================================================

# Emotion keywords (comprehensive)
EMOTION_KEYWORDS = {
    'sadness': [
        'sedih', 'murung', 'down', 'galau', 'terpuruk', 'depresi', 
        'tertekan', 'putus asa', 'hopeless', 'kehilangan', 'kesepian',
        'sepi', 'hampa', 'kosong', 'tidak ada harapan', 'menyerah'
    ],
    'anxiety': [
        'cemas', 'khawatir', 'gelisah', 'nervous', 'panik', 'takut',
        'gugup', 'was-was', 'resah', 'tegang', 'stress', 'stres',
        'overthinking', 'berpikir terus'
    ],
    'fear': [
        'takut', 'ngeri', 'ketakutan', 'fobia', 'menakutkan', 'seram'
    ],
    'anger': [
        'marah', 'kesal', 'frustasi', 'jengkel', 'benci', 'dendam',
        'geram', 'emosi', 'berang', 'dongkol', 'sebal', 'iritasi',
        'irritable', 'mudah tersinggung'
    ],
    'hopelessness': [
        'putus asa', 'tidak ada harapan', 'menyerah', 'bunuh diri',
        'ingin mati', 'mengakhiri hidup', 'lebih baik mati', 
        'tidak ada gunanya', 'sia-sia', 'percuma'
    ],
    'neutral': [
        'baik', 'senang', 'terima kasih', 'halo', 'selamat', 'salam'
    ]
}

# PHQ-9 keywords (clinical indicators)
PHQ9_KEYWORDS = {
    'Q1': [  # Kehilangan minat/kesenangan
        'tidak minat', 'kehilangan minat', 'tidak tertarik', 
        'tidak ada yang menarik', 'tidak ada yang saya suka',
        'bosan dengan semua', 'tidak enjoy', 'tidak senang lagi',
        'kehilangan kesenangan', 'anhedonia'
    ],
    'Q2': [  # Merasa sedih, tertekan, putus asa, ATAU IRRITABLE
        'sedih', 'tertekan', 'depresi', 'down', 'murung', 'galau',
        'putus asa', 'hopeless', 'marah terus', 'mudah marah',
        'irritable', 'frustasi berkepanjangan', 'kesal terus',
        'mood buruk', 'perasaan negatif'
    ],
    'Q3': [  # Kesulitan tidur atau tidur berlebihan
        'tidur', 'insomnia', 'tidak bisa tidur', 'susah tidur', 
        'tidur berlebihan', 'terlalu banyak tidur', 'bangun tengah malam',
        'susah bangun', 'tidur terus', 'hipersomnia'
    ],
    'Q4': [  # Merasa lelah atau tidak berenergi
        'lelah', 'capek', 'tidak berenergi', 'lemas', 'lesu',
        'kelelahan', 'exhausted', 'burnout', 'tidak ada tenaga',
        'lemah', 'letih'
    ],
    'Q5': [  # Nafsu makan berkurang atau berlebihan
        'nafsu makan', 'tidak nafsu', 'tidak mau makan', 
        'makan berlebihan', 'appetite', 'lapar terus', 'tidak lapar',
        'kehilangan selera', 'makan banyak', 'makan sedikit'
    ],
    'Q6': [  # Merasa buruk tentang diri sendiri / merasa gagal
        'gagal', 'tidak berguna', 'merasa buruk', 'rendah diri', 
        'malu pada diri sendiri', 'worthless', 'tidak berharga',
        'tidak ada gunanya', 'mengecewakan', 'bodoh', 'lemah',
        'tidak mampu', 'tidak ada yang mengerti'
    ],
    'Q7': [  # Kesulitan konsentrasi
        'konsentrasi', 'fokus', 'tidak bisa fokus', 'pikiran kacau',
        'susah fokus', 'tidak bisa berpikir jernih', 'pelupa',
        'sulit berkonsentrasi', 'mudah terdistraksi'
    ],
    'Q8': [  # Bergerak/berbicara lambat ATAU sangat gelisah
        'lambat', 'gelisah', 'tidak bisa diam', 'hyperactive',
        'agitasi', 'mondar-mandir', 'bergerak lambat', 'bicara lambat',
        'psychomotor', 'retardasi', 'sangat aktif'
    ],
    'Q9': [  # Pikiran menyakiti diri atau bunuh diri
        'bunuh diri', 'ingin mati', 'mengakhiri hidup', 
        'menyakiti diri', 'suicide', 'self-harm', 'lebih baik mati',
        'tidak ingin hidup', 'suicidal', 'melukai diri'
    ]
}

# ========================================================================
# HELPER FUNCTIONS
# ========================================================================

def is_filled(value):
    """Check if a value is considered 'filled'"""
    if pd.isna(value):
        return False
    if str(value).strip() == '':
        return False
    return True

def detect_emotion_from_text(text, current_emotion=None):
    """Detect emotion based on keywords in text"""
    text_lower = text.lower()
    
    # Score each emotion
    emotion_scores = {}
    
    for emotion, keywords in EMOTION_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            emotion_scores[emotion] = score
    
    if not emotion_scores:
        negative_words = ['tidak', 'tak', 'bukan', 'jangan', 'jgn']
        if any(word in text_lower for word in negative_words):
            return 'sadness'
        return 'neutral'
    
    primary_emotion = max(emotion_scores, key=emotion_scores.get)
    
    # Special handling
    if 'sadness' in emotion_scores and 'anger' in emotion_scores:
        if abs(emotion_scores['sadness'] - emotion_scores['anger']) <= 1:
            primary_emotion = 'sadness'
    
    # CRITICAL: "tidak ada yang mengerti" = sadness, NOT anger
    if 'tidak ada yang mengerti' in text_lower or 'tidak ada yang paham' in text_lower:
        primary_emotion = 'sadness'
    
    return primary_emotion

def detect_phq9_from_text(text, emotion=None, severity=None):
    """Detect PHQ-9 indicators - can be multi-label"""
    text_lower = text.lower()
    
    detected_indicators = []
    
    # Check each PHQ-9 criterion
    for indicator, keywords in PHQ9_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            detected_indicators.append(indicator)
    
    # CRITICAL: Anger/irritability → Q2
    if emotion == 'anger' and severity in ['MEDIUM', 'HIGH']:
        if 'Q2' not in detected_indicators:
            detected_indicators.append('Q2')
    
    # Anger indicators even if emotion not labeled anger
    anger_indicators = ['marah', 'kesal', 'frustasi', 'jengkel', 'iritasi', 'mudah tersinggung', 'emosi']
    if any(kw in text_lower for kw in anger_indicators) and severity != 'LOW':
        if 'Q2' not in detected_indicators:
            detected_indicators.append('Q2')
    
    # Emotional pain/distress
    distress_phrases = ['sakitnya perasaan', 'sakit hati', 'terluka', 'menderita', 'penderitaan', 'kesakitan', 'menyakitkan']
    if any(phrase in text_lower for phrase in distress_phrases):
        if 'Q2' not in detected_indicators:
            detected_indicators.append('Q2')
    
    # Feeling misunderstood/isolated
    isolation_phrases = ['tidak ada yang mengerti', 'tidak ada yang paham', 'sendirian', 'kesepian', 
                        'tidak ada yang peduli', 'diabaikan', 'tidak didengar']
    if any(phrase in text_lower for phrase in isolation_phrases):
        if 'Q2' not in detected_indicators:
            detected_indicators.append('Q2')
        if 'Q6' not in detected_indicators:
            detected_indicators.append('Q6')
    
    # HIGH severity inference
    if severity == 'HIGH' and not detected_indicators:
        if emotion in ['sadness', 'anger', 'hopelessness', 'anxiety']:
            detected_indicators.append('Q2')
    
    # Hopelessness special case
    if emotion == 'hopelessness':
        if 'Q2' not in detected_indicators:
            detected_indicators.append('Q2')
        if severity == 'HIGH' and 'Q6' not in detected_indicators:
            detected_indicators.append('Q6')
    
    # Neutral + LOW → no PHQ-9
    if emotion == 'neutral' and severity == 'LOW':
        return 'NONE'
    
    if not detected_indicators:
        return 'NONE'
    
    # Sort for consistency
    detected_indicators = sorted(set(detected_indicators), 
                                  key=lambda x: int(x[1]) if x != 'NONE' else 0)
    
    return ','.join(detected_indicators)

def determine_severity(emotion, text, phq9):
    """Determine severity based on emotion, text, and PHQ-9"""
    text_lower = text.lower()
    
    high_severity_keywords = ['sangat', 'banget', 'sekali', 'betapa', 'begitu',
                              'terus-menerus', 'setiap hari', 'tidak tahan lagi',
                              'tidak bisa lagi', 'ekstrem', 'parah']
    
    if 'Q9' in str(phq9):
        return 'HIGH'
    
    if emotion == 'hopelessness':
        return 'HIGH'
    
    if any(kw in text_lower for kw in high_severity_keywords):
        return 'HIGH'
    
    if ',' in str(phq9):
        num_indicators = len(str(phq9).split(','))
        if num_indicators >= 3:
            return 'HIGH'
        elif num_indicators >= 2:
            return 'MEDIUM'
    
    if emotion == 'neutral':
        return 'LOW'
    
    if emotion in ['anger', 'sadness', 'anxiety', 'fear']:
        return 'MEDIUM'
    
    return 'LOW'

def complete_row_labels(row):
    """Complete missing labels - CLEAN VERSION (no helper columns in output)"""
    text = str(row['text'])
    
    # Detect emotion
    current_emotion = row['emotion'] if is_filled(row['emotion']) else None
    detected_emotion = detect_emotion_from_text(text, current_emotion)
    
    if not is_filled(row['emotion']):
        row['emotion'] = detected_emotion
    
    # Detect severity (preliminary)
    current_severity = row['severity'] if is_filled(row['severity']) else 'MEDIUM'
    current_emotion = row['emotion'] if is_filled(row['emotion']) else detected_emotion
    
    # Detect PHQ-9
    detected_phq9 = detect_phq9_from_text(text, current_emotion, current_severity)
    
    if not is_filled(row['phq9']):
        row['phq9'] = detected_phq9
    else:
        # Fix NONE when should have value
        if row['phq9'] == 'NONE' and detected_phq9 != 'NONE':
            row['phq9'] = detected_phq9
    
    # Determine severity
    if not is_filled(row['severity']):
        row['severity'] = determine_severity(
            current_emotion, 
            text, 
            row['phq9'] if is_filled(row['phq9']) else detected_phq9
        )
    
    # Determine intent
    if not is_filled(row['intent']):
        emotion = row['emotion'] if is_filled(row['emotion']) else current_emotion
        severity = row['severity'] if is_filled(row['severity']) else 'MEDIUM'
        phq9 = row['phq9'] if is_filled(row['phq9']) else detected_phq9
        
        greeting_keywords = ['halo', 'hi', 'selamat pagi', 'selamat siang', 'selamat malam', 'salam', 'hai']
        farewell_keywords = ['terima kasih', 'thank you', 'sampai jumpa', 'selamat tinggal', 'bye', 'dadah']
        
        text_lower = text.lower()
        
        if any(kw in text_lower for kw in greeting_keywords):
            row['intent'] = 'greeting'
        elif any(kw in text_lower for kw in farewell_keywords):
            row['intent'] = 'farewell'
        elif '?' in text and severity == 'LOW':
            row['intent'] = 'question'
        elif phq9 == 'Q9' or (emotion == 'hopelessness' and severity == 'HIGH'):
            row['intent'] = 'crisis'
        elif emotion in ['sadness', 'anger', 'anxiety', 'fear', 'hopelessness']:
            row['intent'] = 'complaint'
        else:
            row['intent'] = 'neutral_statement'
    
    return row

# ========================================================================
# MAIN EXECUTION
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 1: LOADING DATA")
print(f"{'='*80}")

df = pd.read_csv(INPUT_FILE, encoding='utf-8')

print(f"\n✅ Loaded: {len(df):,} samples")
print(f"   Columns: {list(df.columns)}")

# ========================================================================
# CHECK BEFORE
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 2: BEFORE COMPLETION")
print(f"{'='*80}")

before_complete = (
    df['intent'].notna() & 
    df['emotion'].notna() & 
    df['severity'].notna() & 
    df['phq9'].notna()
).sum()

anger_none_before = ((df['emotion'] == 'anger') & (df['phq9'] == 'NONE')).sum()

print(f"\n   Complete samples: {before_complete:,} ({before_complete/len(df)*100:.1f}%)")
if anger_none_before > 0:
    print(f"   ⚠️  Anger + PHQ-9:NONE: {anger_none_before:,} samples")

# ========================================================================
# APPLY COMPLETION
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 3: APPLYING IMPROVED LABELING")
print(f"{'='*80}")

print(f"\n   Processing {len(df):,} samples...")

df_completed = df.apply(complete_row_labels, axis=1)

# ========================================================================
# CLEAN OUTPUT - KEEP ONLY ORIGINAL COLUMNS
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 4: CLEANING OUTPUT STRUCTURE")
print(f"{'='*80}")

# Define columns to keep (original structure)
columns_to_keep = ['text', 'intent', 'emotion', 'severity', 'phq9', 'source', 'dataset_origin']

# Keep only these columns (in this order)
df_final = df_completed[columns_to_keep].copy()

print(f"\n✅ Cleaned output structure")
print(f"   Keeping columns: {columns_to_keep}")

# ========================================================================
# CHECK AFTER
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 5: AFTER COMPLETION")
print(f"{'='*80}")

after_complete = (
    df_final['intent'].notna() & 
    df_final['emotion'].notna() & 
    df_final['severity'].notna() & 
    df_final['phq9'].notna()
).sum()

anger_none_after = ((df_final['emotion'] == 'anger') & (df_final['phq9'] == 'NONE')).sum()

print(f"\n   Complete samples: {after_complete:,} ({after_complete/len(df_final)*100:.1f}%)")
print(f"   Improvement: +{after_complete - before_complete:,} samples")

if anger_none_before > 0:
    print(f"\n   Anger + PHQ-9:")
    print(f"      Before: {anger_none_before:,} with NONE")
    print(f"      After:  {anger_none_after:,} with NONE")
    print(f"      Fixed:  {anger_none_before - anger_none_after:,} samples ✅")

# ========================================================================
# SAVE
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 6: SAVING CLEAN OUTPUT")
print(f"{'='*80}")

df_final.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

print(f"\n💾 Saved: {OUTPUT_FILE}")
print(f"   Samples: {len(df_final):,}")
print(f"   Complete: {after_complete:,} ({after_complete/len(df_final)*100:.1f}%)")
print(f"   Columns: {list(df_final.columns)}")

# ========================================================================
# SHOW EXAMPLES
# ========================================================================

print(f"\n{'='*80}")
print(f"STEP 7: EXAMPLE FIXES")
print(f"{'='*80}")

# Show problematic sample if exists
problem_sample = df_final[df_final['text'].str.contains('tidak ada yang mengerti betapa sakitnya', case=False, na=False)]

if len(problem_sample) > 0:
    print(f"\n📋 Sample 'tidak ada yang mengerti betapa sakitnya':\n")
    row = problem_sample.iloc[0]
    print(f"   Text:     '{row['text']}'")
    print(f"   Intent:   {row['intent']}")
    print(f"   Emotion:  {row['emotion']}")
    print(f"   Severity: {row['severity']}")
    print(f"   PHQ-9:    {row['phq9']}")
    print()

# Show anger samples with PHQ-9
anger_with_phq9 = df_final[(df_final['emotion'] == 'anger') & (df_final['phq9'] != 'NONE')].head(3)

if len(anger_with_phq9) > 0:
    print(f"\n📋 Examples of Anger with PHQ-9 (Fixed):\n")
    for idx, row in anger_with_phq9.iterrows():
        print(f"   Text:     '{row['text'][:60]}...'")
        print(f"   Emotion:  {row['emotion']}")
        print(f"   Severity: {row['severity']}")
        print(f"   PHQ-9:    {row['phq9']} ✅")
        print()

print(f"\n{'='*80}")
print(f"✅ COMPLETION DONE!")
print(f"{'='*80}")

print(f"\n🎯 SUMMARY:")
print(f"   Input:  {len(df):,} samples")
print(f"   Output: {len(df_final):,} samples")
print(f"   Complete: {after_complete:,} ({after_complete/len(df_final)*100:.1f}%)")
print(f"   Structure: CLEAN (original columns only) ✅")

print(f"\n💡 NEXT STEPS:")
print(f"   1. Review: {OUTPUT_FILE}")
print(f"   2. Run: python create_unified_validation_sample.py")

print(f"\n{'='*80}")