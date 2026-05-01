import openai
import json
import os
from dotenv import load_dotenv
import time
import pandas as pd

# Load API key
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

class MentalHealthDatasetGenerator:
    def __init__(self):
        self.client = openai.OpenAI(api_key=openai.api_key)
        
    def generate_intent_dataset(self, samples_per_intent=50):
        """
        Generate dataset untuk Intent Classification
        """
        print("🔄 Generating Intent Dataset...")
        
        intents = {
            "complaint": "Keluhan atau ungkapan perasaan negatif tentang kondisi mental",
            "crisis": "Ungkapan yang mengindikasikan krisis atau pikiran bunuh diri",
            "greeting": "Sapaan atau pembukaan percakapan",
            "farewell": "Penutup atau perpisahan percakapan",
            "question": "Pertanyaan tentang mental health atau terapi",

        }
        
        dataset = []
        
        for intent, description in intents.items():
            print(f"  Generating {samples_per_intent} samples for '{intent}'...")
            
            prompt = f"""Generate {samples_per_intent} realistic Indonesian language text samples for mental health chatbot.

Intent: {intent}
Description: {description}

Requirements:
- Use natural, conversational Indonesian language
- Include various expressions (formal, informal, slang)
- Make it realistic like real user input
- Vary the length (short to long sentences)
- Include typos occasionally for realism

Return ONLY a JSON array of strings, no explanation:
["sample 1", "sample 2", ...]

Examples for {intent}:
{self._get_intent_examples(intent)}
"""
            
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",  # Lebih murah untuk dataset generation
                    messages=[
                        {"role": "system", "content": "You are a dataset generator for Indonesian mental health chatbot. Generate realistic, diverse samples."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.9  # Higher for more variety
                )
                
                content = response.choices[0].message.content.strip()
                # Parse JSON response
                samples = json.loads(content)
                
                # Add to dataset
                for sample in samples:
                    dataset.append({
                        "text": sample,
                        "intent": intent
                    })
                
                print(f"  ✓ Generated {len(samples)} samples")
                time.sleep(1)  # Rate limiting
                
            except Exception as e:
                print(f"  ✗ Error generating {intent}: {e}")
                continue
        
        # Save dataset
        output_file = "generated_datasets/intent_dataset.json"
        os.makedirs("generated_datasets", exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Intent dataset saved: {output_file}")
        print(f"   Total samples: {len(dataset)}")
        return dataset
    
    def generate_emotion_severity_dataset(self, samples=200):
        """
        Generate dataset untuk Emotion + Severity Detection
        """
        print("\n🔄 Generating Emotion-Severity Dataset...")
        
        emotions = ["sadness", "anxiety", "anger", "fear", "hopelessness", "neutral"]
        severities = ["LOW", "MEDIUM", "HIGH"]
        
        dataset = []
        
        samples_per_combo = samples // (len(emotions) * len(severities))
        
        for emotion in emotions:
            for severity in severities:
                print(f"  Generating {samples_per_combo} samples for {emotion}-{severity}...")
                
                prompt = f"""Generate {samples_per_combo} realistic Indonesian text samples expressing {emotion} with {severity} intensity.

Emotion: {emotion}
Severity: {severity}

Guidelines:
- LOW: Mild expression, situational, temporary
- MEDIUM: Moderate distress, affecting daily life
- HIGH: Severe distress, persistent, overwhelming

Include:
- Natural Indonesian language (formal & informal)
- Real-world scenarios
- Various sentence structures
- Duration indicators (for MEDIUM/HIGH)

Return ONLY a JSON array of strings:
["sample 1", "sample 2", ...]
"""
                
                try:
                    response = self.client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "system", "content": "You are a mental health dataset generator specializing in Indonesian language emotional expressions."},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=0.9
                    )
                    
                    content = response.choices[0].message.content.strip()
                    samples_list = json.loads(content)
                    
                    for sample in samples_list:
                        dataset.append({
                            "text": sample,
                            "emotion": emotion,
                            "severity": severity
                        })
                    
                    print(f"  ✓ Generated {len(samples_list)} samples")
                    time.sleep(1)
                    
                except Exception as e:
                    print(f"  ✗ Error: {e}")
                    continue
        
        # Save dataset
        output_file = "generated_datasets/emotion_severity_dataset.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Emotion-Severity dataset saved: {output_file}")
        print(f"   Total samples: {len(dataset)}")
        return dataset
    
    def generate_phq9_indicators_dataset(self, samples_per_question=30):
        """
        Generate dataset untuk PHQ-9 Domain Detection
        """
        print("\n🔄 Generating PHQ-9 Indicators Dataset...")
        
        phq9_questions = {
            "Q1": "Kehilangan minat atau kesenangan melakukan sesuatu",
            "Q2": "Merasa sedih, tertekan, atau putus asa",
            "Q3": "Kesulitan tidur atau terlalu banyak tidur",
            "Q4": "Merasa lelah atau tidak berenergi",
            "Q5": "Nafsu makan berkurang atau berlebihan",
            "Q6": "Merasa buruk tentang diri sendiri atau merasa gagal",
            "Q7": "Kesulitan berkonsentrasi",
            "Q8": "Bergerak atau berbicara sangat lambat, atau sebaliknya gelisah",
            "Q9": "Pikiran untuk menyakiti diri sendiri atau bunuh diri"
        }
        
        dataset = []
        
        for question_id, description in phq9_questions.items():
            print(f"  Generating {samples_per_question} samples for {question_id}...")
            
            prompt = f"""Generate {samples_per_question} Indonesian text samples that indicate depression symptom related to:

PHQ-9 {question_id}: {description}

Requirements:
- Natural conversational Indonesian
- Express this specific symptom clearly
- Vary the intensity (mild to severe)
- Include different ways people describe this symptom
- Mix direct and indirect expressions

Return ONLY a JSON array of strings:
["sample 1", "sample 2", ...]

Examples:
{self._get_phq9_examples(question_id)}
"""
            
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are generating training data for PHQ-9 depression screening in Indonesian."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.9
                )
                
                content = response.choices[0].message.content.strip()
                samples_list = json.loads(content)
                
                for sample in samples_list:
                    dataset.append({
                        "text": sample,
                        "phq9_indicator": question_id,
                        "description": description
                    })
                
                print(f"  ✓ Generated {len(samples_list)} samples")
                time.sleep(1)
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
                continue
        
        # Save dataset
        output_file = "generated_datasets/phq9_indicators_dataset.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        
        print(f"✅ PHQ-9 Indicators dataset saved: {output_file}")
        print(f"   Total samples: {len(dataset)}")
        return dataset
    
    def _get_intent_examples(self, intent):
        examples = {
            "complaint": '["saya merasa sedih", "akhir-akhir ini ga semangat", "hidup terasa berat banget"]',
            "crisis": '["saya mau bunuh diri", "sudah ga kuat lagi hidup", "lebih baik mati"]',
            "greeting": '["halo", "hi bot", "selamat pagi"]',
            "farewell": '["terima kasih", "sampai jumpa", "bye"]',
            "question": '["apa itu depresi?", "bagaimana cara mengatasi anxiety?", "terapi CBT itu apa?"]',
        }
        return examples.get(intent, '[]')
    
    def _get_phq9_examples(self, question_id):
        examples = {
            "Q1": '["saya ga suka lagi hal yang dulu saya suka", "tidak ada yang menarik buat saya"]',
            "Q2": '["merasa sedih terus", "putus asa dengan hidup"]',
            "Q3": '["susah tidur malam", "kebanyakan tidur tapi tetap capek"]',
            "Q4": '["tidak ada energi sama sekali", "capek terus menerus"]',
            "Q5": '["nafsu makan hilang", "makan terus ga bisa berhenti"]',
            "Q6": '["merasa gagal total", "saya orang yang tidak berguna"]',
            "Q7": '["tidak bisa fokus", "pikiran kacau terus"]',
            "Q8": '["gerak saya lambat", "gelisah terus tidak bisa diam"]',
            "Q9": '["pikiran bunuh diri", "ingin mati saja"]'
        }
        return examples.get(question_id, '[]')
    
    def generate_all_datasets(self):
        """
        Generate semua dataset sekaligus
        """
        print("=" * 50)
        print("🚀 Mental Health Chatbot Dataset Generator")
        print("=" * 50)
        
        # 1. Intent Dataset
        intent_data = self.generate_intent_dataset(samples_per_intent=50)
        
        # 2. Emotion-Severity Dataset
        emotion_data = self.generate_emotion_severity_dataset(samples=200)
        
        # 3. PHQ-9 Indicators Dataset
        phq9_data = self.generate_phq9_indicators_dataset(samples_per_question=30)
        
        print("\n" + "=" * 50)
        print("✅ ALL DATASETS GENERATED SUCCESSFULLY!")
        print("=" * 50)
        print(f"Intent samples: {len(intent_data)}")
        print(f"Emotion-Severity samples: {len(emotion_data)}")
        print(f"PHQ-9 Indicators samples: {len(phq9_data)}")
        print(f"\nTotal: {len(intent_data) + len(emotion_data) + len(phq9_data)} samples")
        
        # Create summary
        summary = {
            "intent_dataset": {
                "file": "generated_datasets/intent_dataset.json",
                "samples": len(intent_data),
                "classes": list(set([d["intent"] for d in intent_data]))
            },
            "emotion_severity_dataset": {
                "file": "generated_datasets/emotion_severity_dataset.json",
                "samples": len(emotion_data),
                "emotions": list(set([d["emotion"] for d in emotion_data])),
                "severities": list(set([d["severity"] for d in emotion_data]))
            },
            "phq9_indicators_dataset": {
                "file": "generated_datasets/phq9_indicators_dataset.json",
                "samples": len(phq9_data),
                "indicators": list(set([d["phq9_indicator"] for d in phq9_data]))
            }
        }
        
        with open("generated_datasets/dataset_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n📊 Summary saved to: generated_datasets/dataset_summary.json")

if __name__ == "__main__":
    generator = MentalHealthDatasetGenerator()
    generator.generate_all_datasets()