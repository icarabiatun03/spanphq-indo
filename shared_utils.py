"""
shared_utils.py
===============
Utilitas bersama untuk semua eksperimen SpanPHQ-Indo.

Perubahan v2:
- Menghapus kelas phq9_response dari INTENT_CLASSES
- phq9_response → complaint (relabeling dataset v2)
- INTENT_CLASSES sekarang 6 kelas
"""

import os
import csv
import json
import numpy as np
from datetime import datetime
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

# ==================== KONFIGURASI LABEL ====================

INTENT_CLASSES = [
    'crisis', 'complaint', 'farewell',
    'question', 'neutral_statement', 'greeting'
]

EMOTION_CLASSES = [
    'hopelessness', 'fear', 'anxiety',
    'sadness', 'neutral', 'anger'
]

SEVERITY_CLASSES = ['HIGH', 'MEDIUM', 'LOW']

SYMPTOM_NAMES = [
    "Q1 Kurang Minat", "Q2 Murung", "Q3 Gangguan Tidur",
    "Q4 Kurang Energi", "Q5 Gangguan Makan", "Q6 Rendah Diri",
    "Q7 Konsentrasi", "Q8 Psikomotor", "Q9 Ideasi Bunuh Diri",
]

PHQ_DESCRIPTIONS = [
    "Kurang tertarik atau kurang suka dalam melakukan apapun",
    "Merasa murung, pilu, atau putus asa",
    "Sulit untuk tidur atau bertahan tidur, atau terlalu banyak tidur",
    "Merasa lelah atau kurang bertenaga",
    "Kurang nafsu makan atau makan terlalu banyak",
    "Merasa buruk akan diri sendiri atau merasa bahwa anda adalah orang yang gagal",
    "Sulit berkonsentrasi pada sesuatu",
    "Bergerak atau berbicara sangat lambat atau sebaliknya sangat gelisah",
    "Memikirkan bahwa anda lebih baik mati atau melukai diri sendiri",
]

# ==================== METRIK PHQ-9 ====================

def compute_phq9_metrics(all_labels, all_preds, symptom_names=None):
    """
    Hitung metrik evaluasi untuk tugas PHQ-9 multi-label.
    Input: array 2D (N, 9)
    """
    if symptom_names is None:
        symptom_names = SYMPTOM_NAMES

    metrics = {
        "macro_f1":    f1_score(all_labels, all_preds, average="macro",    zero_division=0),
        "micro_f1":    f1_score(all_labels, all_preds, average="micro",    zero_division=0),
        "weighted_f1": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        "accuracy":    accuracy_score(all_labels.flatten(), all_preds.flatten()),
    }

    # Jaccard Score
    jac = []
    for i in range(len(all_preds)):
        p = all_preds[i].astype(bool)
        t = all_labels[i].astype(bool)
        u = np.logical_or(p, t).sum()
        jac.append(np.logical_and(p, t).sum() / u if u > 0 else 1.0)
    metrics["jaccard"] = float(np.mean(jac))

    # Hamming Loss
    metrics["hamming_loss"] = float(np.mean(all_preds != all_labels))

    # Per-indikator
    metrics["per_indicator"] = {}
    for i, name in enumerate(symptom_names):
        metrics["per_indicator"][name] = {
            "f1":        round(f1_score(all_labels[:, i],    all_preds[:, i], zero_division=0), 4),
            "precision": round(precision_score(all_labels[:, i], all_preds[:, i], zero_division=0), 4),
            "recall":    round(recall_score(all_labels[:, i],    all_preds[:, i], zero_division=0), 4),
            "support":   int(all_labels[:, i].sum()),
        }

    return metrics


# ==================== SINGLE TASK LOGGER ====================

class SingleTaskLogger:
    """Logger untuk eksperimen single-task (Eks1 dan Eks3)."""

    def __init__(self, experiment_name, log_dir, config):
        self.experiment_name = experiment_name
        self.log_dir = log_dir
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.history = []

        os.makedirs(log_dir, exist_ok=True)

        self.json_path = os.path.join(log_dir, f"{experiment_name}_{self.run_id}.json")
        self.csv_path  = os.path.join(log_dir, f"{experiment_name}_{self.run_id}.csv")
        self.txt_path  = os.path.join(log_dir, f"{experiment_name}_{self.run_id}.txt")

        # Init CSV
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "Epoch", "Train Loss", "Val Loss",
                "Val PHQ9 MacroF1", "Val Intent MacroF1",
                "Val Emotion MacroF1", "Val Severity MacroF1", "Best?"
            ])

        # Init TXT
        with open(self.txt_path, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write(f"TRAINING LOG -- {experiment_name}\n")
            f.write(f"Run ID    : {self.run_id}\n")
            f.write(f"Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Encoder   : {getattr(config, 'MODEL_NAME', 'N/A')}\n")
            f.write(f"Dataset   : unified_dataset_v2.csv (6 intent classes)\n")
            f.write("=" * 70 + "\n\n")

        print(f"[Logger] Log disimpan di: {log_dir}/")

    def log_epoch(self, epoch, train_loss, val_loss, val_metrics, is_best):
        phq9_f1    = val_metrics.get("phq9", {}).get("macro_f1", 0.0)
        intent_f1  = val_metrics.get("intent", {}).get("f1_macro", 0.0)
        emotion_f1 = val_metrics.get("emotion", {}).get("f1_macro", 0.0)
        sev_f1     = val_metrics.get("severity", {}).get("f1_macro", 0.0)

        record = {
            "epoch":      epoch,
            "train_loss": round(train_loss, 4),
            "val_loss":   round(val_loss, 4),
            "val_phq9_macro_f1":    round(phq9_f1, 4),
            "val_intent_macro_f1":  round(intent_f1, 4),
            "val_emotion_macro_f1": round(emotion_f1, 4),
            "val_severity_macro_f1": round(sev_f1, 4),
            "is_best": is_best,
        }
        self.history.append(record)

        # JSON
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump({
                "experiment": self.experiment_name,
                "run_id": self.run_id,
                "history": self.history
            }, f, indent=2)

        # CSV
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, record["train_loss"], record["val_loss"],
                record["val_phq9_macro_f1"], record["val_intent_macro_f1"],
                record["val_emotion_macro_f1"], record["val_severity_macro_f1"],
                "BEST" if is_best else ""
            ])

        # TXT
        with open(self.txt_path, "a", encoding="utf-8") as f:
            if epoch == 1:
                f.write(f"{'Ep':>4} | {'PHQ9F1':>7} | {'IntF1':>7} | "
                        f"{'EmoF1':>7} | {'SevF1':>7} | {'ValLoss':>8} | Best\n")
                f.write("-" * 60 + "\n")
            bm = " <- BEST" if is_best else ""
            f.write(
                f"{epoch:>4} | {phq9_f1:>7.4f} | {intent_f1:>7.4f} | "
                f"{emotion_f1:>7.4f} | {sev_f1:>7.4f} | {val_loss:>8.4f} |{bm}\n"
            )

    def finalize(self, test_metrics, actual_epochs, best_val_f1):
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 70 + "\nHASIL TEST AKHIR\n")
            f.write(f"  Epoch: {actual_epochs} | Best Val PHQ9 F1: {best_val_f1:.4f}\n\n")

            phq9 = test_metrics.get("phq9", {})
            for k in ["macro_f1", "micro_f1", "weighted_f1", "jaccard", "hamming_loss"]:
                if k in phq9:
                    f.write(f"  PHQ9 {k:<20} {phq9[k]:>10.4f}\n")

            f.write("\n  Per-Indikator:\n")
            for name, v in phq9.get("per_indicator", {}).items():
                f.write(f"    {name}: F1={v['f1']:.4f} "
                        f"P={v['precision']:.4f} R={v['recall']:.4f} "
                        f"N={v['support']}\n")

            for task in ["intent", "emotion", "severity"]:
                m = test_metrics.get(task, {})
                f.write(f"\n  {task.upper()}: "
                        f"acc={m.get('accuracy', 0):.4f} "
                        f"f1_macro={m.get('f1_macro', 0):.4f}\n")

            f.write("=" * 70 + "\n")

        print(f"[Logger] Final log: {self.txt_path}")