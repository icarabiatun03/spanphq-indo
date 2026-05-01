import json
import random
import os

class IndonesianDataAugmenter:
    def __init__(self):
        # Synonyms untuk augmentasi
        self.synonyms = {
            "sedih": ["galau", "down", "murung", "bersedih", "duka"],
            "senang": ["bahagia", "gembira", "happy", "suka", "riang"],
            "lelah": ["capek", "letih", "lemas", "ga bertenaga", "penat"],
            "susah": ["sulit", "ga bisa", "tidak bisa", "kesulitan", "repot"],
            "tidur": ["bobo", "istirahat", "rebahan", "tiduran"],
            "makan": ["minum", "konsumsi", "ngopi", "minum obat"],
            "saya": ["aku", "gue", "gw", "saya", "ane"],
            "sangat": ["banget", "sekali", "amat", "bener-bener"],
            "tidak": ["ga", "gak", "enggak", "tak", "kagak"],
            "terus": ["trus", "terus-terusan", "mulu", "melulu"],
            "merasa": ["ngerasa", "rasa", "berasa"],
            "hari": ["harian", "tiap hari", "setiap hari"],
            "pikir": ["mikir", "berpikir", "kepikiran"],
            "ingin": ["pengen", "mau", "berkeinginan"],
            "hidup": ["kehidupan", "nyawa", "jiwa"],
            "kerja": ["bekerja", "kerjaan", "ngerjain"],
            "teman": ["kawan", "sobat", "sahabat", "temen"],
            "keluarga": ["orangtua", "ortu", "saudara"],
            "masalah": ["problem", "persoalan", "kesulitan"],
            "baik": ["oke", "ok", "bagus", "fine"],
            "buruk": ["jelek", "ga bagus", "parah", "ngga baik"]
        }
        
        # Typo simulation (realistis untuk Indonesian texting)
        self.typo_map = {
            "saya": ["syaa", "sya", "saaya", "sya"],
            "tidak": ["tdak", "tidka", "tdk", "ga"],
            "sedih": ["sedh", "sedihh", "sdih"],
            "banget": ["bgt", "bngett", "bangt", "bgt"],
            "dengan": ["dgn", "dg", "dngn"],
            "yang": ["yg", "yng", "yag"],
            "untuk": ["utk", "untk", "buat"],
            "sudah": ["sdh", "udah", "udh", "dah"],
            "sama": ["sm", "sma", "sama"],
            "terus": ["trs", "trus", "truss"],
            "seperti": ["kyk", "kayak", "spt"],
            "sekali": ["bgt", "skali", "skli"],
            "merasa": ["mrsa", "berasa", "brasa"]
        }
        
        # Filler words untuk variasi
        self.fillers = ["nih", "sih", "deh", "dong", "lho", "kan", "ya"]
        
        # Casual variations
        self.casual_replacements = {
            "saya merasa": ["gue ngerasa", "aku rasa", "rasanya"],
            "sangat sedih": ["sedih banget", "down parah", "galau berat"],
            "tidak bisa": ["ga bisa", "gabisa", "ngga bisa", "ga bisa"],
            "setiap hari": ["tiap hari", "harian", "tiap harinya"],
            "tidak ada": ["ga ada", "gaada", "ngga ada"]
        }
    
    def augment_synonym(self, text):
        """Replace kata dengan sinonim"""
        words = text.split()
        new_words = []
        for word in words:
            word_lower = word.lower()
            if word_lower in self.synonyms and random.random() > 0.5:
                new_words.append(random.choice(self.synonyms[word_lower]))
            else:
                new_words.append(word)
        return " ".join(new_words)
    
    def augment_typo(self, text):
        """Tambah typo realistis (30% chance)"""
        words = text.split()
        if random.random() < 0.3 and len(words) > 2:  # 30% chance typo
            idx = random.randint(0, len(words)-1)
            word = words[idx].lower()
            if word in self.typo_map:
                words[idx] = random.choice(self.typo_map[word])
        return " ".join(words)
    
    def augment_case(self, text):
        """Variasi kapitalisasi"""
        choice = random.random()
        if choice < 0.3:
            return text.lower()
        elif choice < 0.6:
            return text.capitalize()
        else:
            return text
    
    def augment_filler(self, text):
        """Tambah filler words (Indonesian casual speech)"""
        if random.random() < 0.3:  # 30% chance
            words = text.split()
            if len(words) > 3:
                insert_pos = random.randint(1, len(words)-1)
                filler = random.choice(self.fillers)
                words.insert(insert_pos, filler)
                return " ".join(words)
        return text
    
    def augment_casual(self, text):
        """Replace formal phrases dengan casual variations"""
        for formal, casuals in self.casual_replacements.items():
            if formal in text.lower():
                casual = random.choice(casuals)
                text = text.lower().replace(formal, casual)
                break
        return text
    
    def augment_one_sample(self, text, aggressive=False):
        """
        Augment satu sample dengan multiple techniques
        aggressive=True untuk lebih banyak variasi
        """
        aug_text = text
        
        # Apply techniques randomly
        techniques = [
            (self.augment_synonym, 0.6),
            (self.augment_typo, 0.3),
            (self.augment_filler, 0.3),
            (self.augment_casual, 0.4)
        ]
        
        if aggressive:
            # Increase probability
            techniques = [(fn, prob * 1.5) for fn, prob in techniques]
        
        for augment_fn, probability in techniques:
            if random.random() < probability:
                aug_text = augment_fn(aug_text)
        
        # Always apply case variation
        aug_text = self.augment_case(aug_text)
        
        return aug_text
    
    def augment_dataset(self, input_file, output_file, multiplier=2, aggressive=False):
        """
        Augment dataset dengan berbagai teknik
        
        Args:
            input_file: Path to input JSON dataset
            output_file: Path to save augmented dataset
            multiplier: How many versions per original sample (default 2 = 2x data)
            aggressive: Use more aggressive augmentation
        """
        print(f"\n{'='*60}")
        print(f"🔄 Augmenting: {input_file}")
        print(f"{'='*60}")
        
        # Load dataset
        if not os.path.exists(input_file):
            print(f"❌ Error: File not found: {input_file}")
            return None
        
        with open(input_file, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        original_count = len(dataset)
        print(f"📊 Original samples: {original_count}")
        print(f"🎯 Target multiplier: {multiplier}x")
        print(f"⚡ Aggressive mode: {'ON' if aggressive else 'OFF'}")
        
        augmented = []
        
        # Keep original data
        augmented.extend(dataset)
        
        # Generate augmented versions
        for item in dataset:
            original_text = item["text"]
            
            # Generate (multiplier - 1) augmented versions
            attempts = 0
            generated = 0
            max_attempts = (multiplier - 1) * 3  # Try harder to get unique
            
            seen_texts = {original_text.lower()}
            
            while generated < (multiplier - 1) and attempts < max_attempts:
                attempts += 1
                aug_text = self.augment_one_sample(original_text, aggressive)
                
                # Check uniqueness
                if aug_text.lower() not in seen_texts:
                    aug_item = item.copy()
                    aug_item["text"] = aug_text
                    augmented.append(aug_item)
                    seen_texts.add(aug_text.lower())
                    generated += 1
        
        # Save augmented dataset
        os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(augmented, f, ensure_ascii=False, indent=2)
        
        final_count = len(augmented)
        print(f"\n✅ Augmentation complete!")
        print(f"   Original:  {original_count:,} samples")
        print(f"   Augmented: {final_count:,} samples")
        print(f"   Actual multiplier: {final_count/original_count:.2f}x")
        print(f"   Output: {output_file}")
        print(f"{'='*60}\n")
        
        return augmented
    
    def augment_all_datasets(self, multiplier=3, aggressive=False):
        """
        Augment semua dataset yang ada
        """
        print("\n" + "="*60)
        print("🚀 Batch Augmentation: All Datasets")
        print("="*60)
        
        datasets = [
            ("generated_datasets/intent_dataset.json", 
             "generated_datasets/intent_dataset_augmented.json"),
            ("generated_datasets/emotion_severity_dataset.json",
             "generated_datasets/emotion_severity_dataset_augmented.json"),
            ("generated_datasets/phq9_indicators_dataset.json",
             "generated_datasets/phq9_indicators_dataset_augmented.json")
        ]
        
        results = []
        
        for input_file, output_file in datasets:
            result = self.augment_dataset(input_file, output_file, multiplier, aggressive)
            if result:
                results.append({
                    "input": input_file,
                    "output": output_file,
                    "samples": len(result)
                })
        
        # Summary
        print("\n" + "="*60)
        print("📊 Augmentation Summary")
        print("="*60)
        total_samples = 0
        for result in results:
            print(f"✅ {result['output'].split('/')[-1]}")
            print(f"   Samples: {result['samples']:,}")
            total_samples += result['samples']
        
        print(f"\n🎉 Total augmented samples: {total_samples:,}")
        print("="*60)
        
        return results

if __name__ == "__main__":
    augmenter = IndonesianDataAugmenter()
    
    print("🎯 Indonesian Mental Health Dataset Augmenter")
    print("\nOptions:")
    print("1. Augment all datasets (3x multiplier)")
    print("2. Augment all datasets (5x multiplier, aggressive)")
    print("3. Augment specific dataset")
    
    choice = input("\nEnter choice (1/2/3) or press Enter for option 1: ").strip()
    
    if choice == "2":
        augmenter.augment_all_datasets(multiplier=5, aggressive=True)
    elif choice == "3":
        print("\nAvailable datasets:")
        print("1. Intent dataset")
        print("2. Emotion-Severity dataset")
        print("3. PHQ-9 Indicators dataset")
        
        dataset_choice = input("Select dataset (1/2/3): ").strip()
        multiplier = int(input("Multiplier (2-10): ") or "3")
        aggressive = input("Aggressive mode? (y/n): ").lower() == 'y'
        
        dataset_map = {
            "1": ("generated_datasets/intent_dataset.json",
                  "generated_datasets/intent_dataset_augmented.json"),
            "2": ("generated_datasets/emotion_severity_dataset.json",
                  "generated_datasets/emotion_severity_dataset_augmented.json"),
            "3": ("generated_datasets/phq9_indicators_dataset.json",
                  "generated_datasets/phq9_indicators_dataset_augmented.json")
        }
        
        if dataset_choice in dataset_map:
            input_file, output_file = dataset_map[dataset_choice]
            augmenter.augment_dataset(input_file, output_file, multiplier, aggressive)
    else:
        # Default: option 1
        augmenter.augment_all_datasets(multiplier=3, aggressive=False)
    
    print("\n✅ Done! Check the generated_datasets/ folder for augmented files.")