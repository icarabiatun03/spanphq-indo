import pandas as pd

def complete_labels(row):
    """
    Complete missing labels based on heuristics
    """
    text = str(row['text']).lower()
    
    # If from intent dataset (has intent, missing others)
    if pd.notna(row.get('intent')) and pd.isna(row.get('emotion')):
        intent = row['intent']
        
        # Neutral intents
        if intent in ['greeting', 'farewell', 'acknowledgment']:
            row['emotion'] = 'neutral'
            row['severity'] = 'LOW'
            row['phq9'] = 'NONE'
        
        # Question intent
        elif intent == 'question':
            row['emotion'] = 'neutral'
            row['severity'] = 'LOW'
            row['phq9'] = 'NONE'
        
        # Complaint intent
        elif intent == 'complaint':
            # Try to detect emotion from keywords
            if any(word in text for word in ['sedih', 'murung', 'down']):
                row['emotion'] = 'sadness'
                row['severity'] = 'MEDIUM'
                row['phq9'] = 'Q2'
            elif any(word in text for word in ['cemas', 'khawatir', 'takut']):
                row['emotion'] = 'anxiety'
                row['severity'] = 'MEDIUM'
                row['phq9'] = 'Q3'
            else:
                row['emotion'] = 'sadness'  # default
                row['severity'] = 'MEDIUM'
                row['phq9'] = 'Q2'
        
        # Crisis intent
        elif intent == 'crisis':
            row['emotion'] = 'hopelessness'
            row['severity'] = 'HIGH'
            row['phq9'] = 'Q9'  # or Q2,Q9
    
    # If from emotion dataset (has emotion+severity, missing intent+phq9)
    elif pd.notna(row.get('emotion')) and pd.isna(row.get('intent')):
        emotion = row['emotion']
        severity = row['severity']
        
        # Determine intent
        if emotion == 'neutral':
            row['intent'] = 'neutral_statement'
            row['phq9'] = 'NONE'
        elif severity == 'HIGH':
            row['intent'] = 'crisis' if emotion == 'hopelessness' else 'complaint'
        else:
            row['intent'] = 'complaint'
        
        # Map to PHQ-9
        emotion_to_phq9 = {
            'sadness': 'Q2',
            'anxiety': 'Q3',
            'hopelessness': 'Q2',
            'fear': 'Q3',
            'anger': 'Q2',
            'neutral': 'NONE'
        }
        row['phq9'] = emotion_to_phq9.get(emotion, 'NONE')
    
    # If from PHQ-9 dataset (has phq9, missing others)
    elif pd.notna(row.get('phq9')) and pd.isna(row.get('emotion')):
        phq9 = row['phq9']
        
        # Map to emotion
        phq9_to_emotion = {
            'Q1': 'hopelessness',
            'Q2': 'sadness',
            'Q3': 'anxiety',
            'Q4': 'neutral',
            'Q5': 'neutral',
            'Q6': 'sadness',
            'Q7': 'neutral',
            'Q8': 'anxiety',
            'Q9': 'hopelessness'
        }
        
        row['emotion'] = phq9_to_emotion.get(phq9, 'sadness')
        row['severity'] = 'HIGH' if phq9 == 'Q9' else 'MEDIUM'
        row['intent'] = 'crisis' if phq9 == 'Q9' else 'complaint'
    
    return row

