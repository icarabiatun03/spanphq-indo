"""
SpanPHQ — Replikasi pada Dataset PRIMATE
=========================================
Tujuan : Verifikasi implementasi SpanPHQ-Indo dengan menguji pada
         dataset PRIMATE (Gupta et al., 2022) yang digunakan Zhang et al. (2023).
         Jika hasil mendekati Zhang (macro-F1 ~68.84%), maka implementasi
         dianggap valid dan perbedaan performa pada dataset Indonesia
         dapat dikaitkan pada karakteristik dataset, bukan pada bug kode.

Perbedaan dari spanphq_indo (DOKUMENTASI EKSPLISIT):
  1. Encoder  : bert-base-uncased (bukan IndoBERT) — mengikuti Zhang
  2. PHQ desc : Bahasa Inggris (bukan Indonesia)   — mengikuti Zhang
  3. SCA blocks: 3 (bukan 2) — optimal PRIMATE per Section 6.3 Zhang
  4. pos_weight: TIDAK digunakan — mengikuti Zhang (BCE standar)
  5. MAX_LENGTH: 512 dengan truncation — mengikuti Zhang
  6. Batch    : micro=2, accum=4 → efektif=8 — mengikuti Zhang (batch=8)
  7. Evaluasi : Single split (bukan 10-fold CV) — keterbatasan komputasi
  8. Data     : PRIMATE JSON (bukan unified_dataset.csv)

Referensi:
  Zhang et al. (2023) - PHQ-aware depressive symptoms identification
  with similarity contrastive learning on social media.
  Information Processing and Management, 60, 103417.
  Section 5.1 (PRIMATE dataset), 5.4 (konfigurasi), 6.3 (hyperparameter)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup,
    logging,
)
import numpy as np
import json
import os
import csv
from datetime import datetime
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
import warnings

warnings.filterwarnings("ignore")
logging.set_verbosity_error()


# ==================== KONFIGURASI ====================
class Config:
    MODEL_NAME     = "bert-base-uncased"
    MAX_LENGTH     = 512
    PHQ_MAX_LENGTH = 64

    MICRO_BATCH_SIZE = 2
    GRAD_ACCUM_STEPS = 4       # efektif batch = 2 × 4 = 8
    LEARNING_RATE    = 2e-5
    NUM_EPOCHS       = 30
    WARMUP_RATIO     = 0.1
    WEIGHT_DECAY     = 0.01
    DROPOUT_RATE     = 0.2

    EARLY_STOPPING_PATIENCE = 8

    TEST_SPLIT = 0.15
    VAL_SPLIT  = 0.15
    SEED       = 42

    SCA_NUM_HEADS  = 4
    SCA_NUM_BLOCKS = 3

    TEMPERATURE       = 0.07
    JACCARD_THRESHOLD = 0.3
    ALPHA             = 0.3

    PHQ_DESCRIPTIONS = [
        "Little interest or pleasure in doing things",
        "Feeling down, depressed, or hopeless",
        "Trouble falling or staying asleep, or sleeping too much",
        "Feeling tired or having little energy",
        "Poor appetite or overeating",
        (
            "Feeling bad about yourself or that you are a failure "
            "or have let yourself or your family down"
        ),
        (
            "Trouble concentrating on things, such as reading "
            "the newspaper or watching television"
        ),
        (
            "Moving or speaking so slowly that other people could "
            "have noticed. Or the opposite — being so fidgety or "
            "restless that you have been moving around a lot more "
            "than usual"
        ),
        (
            "Thoughts that you would be better off dead, "
            "or of hurting yourself in some way"
        ),
    ]

    SYMPTOM_MAP = {
        "Little-interest-or-pleasure-in-doing ": 0,
        "Feeling-down-depressed-or-hopeless": 1,
        "Trouble-falling-or-staying-asleep-or-sleeping-too-much": 2,
        "Feeling-tired-or-having-little-energy": 3,
        "Poor-appetite-or-overeating": 4,
        (
            "Feeling-bad-about-yourself-or-that-you-are-a-failure"
            "-or-have-let-yourself-or-your-family-down"
        ): 5,
        (
            "Trouble-concentrating-on-things-such-as-reading-the"
            "-newspaper-or-watching-television"
        ): 6,
        (
            "Moving-or-speaking-so-slowly-that-other-people-could"
            "-have-noticed-Or-the-opposite-being-so-fidgety-or-restless"
            "-that-you-have-been-moving-around-a-lot-more-than-usual"
        ): 7,
        (
            "Thoughts-that-you-would-be-better-off-dead-or-of"
            "-hurting-yourself-in-some-way"
        ): 8,
    }

    SYMPTOM_NAMES = [
        "S1 (Lack of Interest)",
        "S2 (Feeling Down)",
        "S3 (Sleeping Disorder)",
        "S4 (Lack of Energy)",
        "S5 (Eating Disorder)",
        "S6 (Low Self-Esteem)",
        "S7 (Concentration Problem)",
        "S8 (Hyper/Lower Activity)",
        "S9 (Self-Harm)",
    ]

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")

    DATA_PATH      = "primate_dataset.json"
    CHECKPOINT_DIR = "checkpoints_primate"
    OUTPUT_DIR     = "outputs_primate"
    LOG_DIR        = "logs_primate"

    def __init__(self):
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)
        self.EFFECTIVE_BATCH_SIZE = self.MICRO_BATCH_SIZE * self.GRAD_ACCUM_STEPS
        # Timestamp untuk identifikasi run
        self.RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")


# ==================== TRAINING LOGGER ====================
class TrainingLogger:
    """
    Menyimpan log training ke dua format:
      1. JSON — lengkap dengan semua metrik per epoch
      2. CSV  — ringkasan per epoch, mudah dibuka di Excel/Spreadsheet
      3. TXT  — human-readable untuk lampiran tesis
    """

    def __init__(self, config: Config):
        self.config   = config
        self.run_id   = config.RUN_ID
        self.log_dir  = config.LOG_DIR
        self.history  = []

        # Path file log
        self.json_path = os.path.join(self.log_dir, f"training_log_{self.run_id}.json")
        self.csv_path  = os.path.join(self.log_dir, f"training_log_{self.run_id}.csv")
        self.txt_path  = os.path.join(self.log_dir, f"training_log_{self.run_id}.txt")

        # Inisialisasi CSV dengan header
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Epoch", "Train Loss", "BCE Loss", "SCL Loss",
                "Val Loss", "Val Macro-F1", "Val Micro-F1",
                "Val Jaccard", "Best?"
            ])

        # Inisialisasi TXT header
        with open(self.txt_path, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("TRAINING LOG — SpanPHQ PRIMATE Replication\n")
            f.write(f"Run ID    : {self.run_id}\n")
            f.write(f"Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Encoder   : {config.MODEL_NAME}\n")
            f.write(f"Batch     : micro={config.MICRO_BATCH_SIZE}, "
                    f"accum={config.GRAD_ACCUM_STEPS}, "
                    f"efektif={config.EFFECTIVE_BATCH_SIZE}\n")
            f.write(f"SCA blocks: {config.SCA_NUM_BLOCKS}\n")
            f.write(f"Target    : Zhang et al. (2023) PRIMATE macro-F1 = 68.84%\n")
            f.write("=" * 80 + "\n\n")
            f.write(
                f"{'Epoch':>6} | {'Train Loss':>10} | {'BCE':>8} | {'SCL':>8} | "
                f"{'Val Loss':>8} | {'Val F1':>8} | {'Jaccard':>7} | {'Best':>6}\n"
            )
            f.write("-" * 80 + "\n")

        print(f"Training log akan disimpan di:")
        print(f"  JSON : {self.json_path}")
        print(f"  CSV  : {self.csv_path}")
        print(f"  TXT  : {self.txt_path}")

    def log_epoch(self, epoch, train_losses, val_loss, val_metrics, is_best):
        """Catat satu epoch ke semua format log."""
        record = {
            "epoch":         epoch,
            "train_loss":    round(train_losses["total"], 4),
            "train_bce":     round(train_losses["bce"],   4),
            "train_scl":     round(train_losses["scl"],   4),
            "val_loss":      round(val_loss,               4),
            "val_macro_f1":  round(val_metrics["macro_f1"],  4),
            "val_micro_f1":  round(val_metrics["micro_f1"],  4),
            "val_jaccard":   round(val_metrics["jaccard"],   4),
            "is_best":       is_best,
        }
        self.history.append(record)

        # Update JSON (tulis ulang seluruh history)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump({
                "run_id":  self.run_id,
                "config": {
                    "model":        self.config.MODEL_NAME,
                    "sca_blocks":   self.config.SCA_NUM_BLOCKS,
                    "micro_batch":  self.config.MICRO_BATCH_SIZE,
                    "grad_accum":   self.config.GRAD_ACCUM_STEPS,
                    "eff_batch":    self.config.EFFECTIVE_BATCH_SIZE,
                    "lr":           self.config.LEARNING_RATE,
                    "dropout":      self.config.DROPOUT_RATE,
                    "alpha":        self.config.ALPHA,
                    "temperature":  self.config.TEMPERATURE,
                },
                "history": self.history
            }, f, indent=2)

        # Append CSV
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                record["train_loss"],
                record["train_bce"],
                record["train_scl"],
                record["val_loss"],
                record["val_macro_f1"],
                record["val_micro_f1"],
                record["val_jaccard"],
                "BEST" if is_best else "",
            ])

        # Append TXT
        with open(self.txt_path, "a", encoding="utf-8") as f:
            best_mark = " ← BEST" if is_best else ""
            f.write(
                f"{epoch:>6} | {record['train_loss']:>10.4f} | "
                f"{record['train_bce']:>8.4f} | {record['train_scl']:>8.4f} | "
                f"{record['val_loss']:>8.4f} | {record['val_macro_f1']:>8.4f} | "
                f"{record['val_jaccard']:>7.4f} | {best_mark}\n"
            )

    def finalize(self, test_metrics, actual_epochs, best_val_f1):
        """Tulis ringkasan akhir ke TXT."""
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write("-" * 80 + "\n\n")
            f.write("HASIL TEST AKHIR\n")
            f.write(f"  Training selesai : {actual_epochs} epoch\n")
            f.write(f"  Best Val F1      : {best_val_f1:.4f}\n\n")
            f.write(f"  {'Metrik':<20} {'Nilai':>10}   {'Zhang PRIMATE':>15}\n")
            f.write(f"  {'-'*50}\n")
            f.write(f"  {'Macro-F1':<20} {test_metrics['macro_f1']:>10.4f}   {'0.6884':>15}\n")
            f.write(f"  {'Micro-F1':<20} {test_metrics['micro_f1']:>10.4f}   {'0.7592':>15}\n")
            f.write(f"  {'Weighted-F1':<20} {test_metrics['weighted_f1']:>10.4f}   {'0.7665':>15}\n")
            f.write(f"  {'Jaccard':<20} {test_metrics['jaccard']:>10.4f}   {'0.6382':>15}\n")
            f.write(f"  {'Hamming Loss':<20} {test_metrics['hamming_loss']:>10.4f}   {'0.1832':>15}\n")
            f.write(f"\n  Per-Symptom F1:\n")
            for name, val in test_metrics["per_symptom"].items():
                f.write(f"    {name:<35} {val:.4f}\n")
            delta = (test_metrics['macro_f1'] - 0.6884) * 100
            f.write(f"\n  Selisih dari Zhang: {delta:+.2f}%\n")
            if abs(delta) <= 3.0:
                f.write("  Status: DALAM RENTANG WAJAR (±3%) — implementasi valid\n")
            elif abs(delta) <= 5.0:
                f.write("  Status: MENDEKATI (±5%) — mungkin karena perbedaan evaluasi\n")
            else:
                f.write("  Status: PERLU DICERMATI — selisih >5%\n")
            f.write("\n  Catatan: Zhang menggunakan 10-fold CV, implementasi ini single split.\n")
            f.write("=" * 80 + "\n")

        print(f"\nLog training tersimpan di folder: {self.log_dir}/")


# ==================== DATA PROCESSOR ====================
class PRIMATEProcessor:
    def __init__(self, config: Config):
        self.config = config

    def load(self, json_path: str):
        print(f"Loading PRIMATE dataset: {json_path}")
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        print(f"Total raw samples: {len(raw)}")

        texts, labels = [], []
        skipped = 0

        for item in raw:
            title     = item.get("post_title", "").strip()
            text      = item.get("post_text",  "").strip()
            full_text = f"{title}. {text}" if title else text

            if not full_text.strip():
                skipped += 1
                continue

            label_vec = np.zeros(9, dtype=np.float32)
            for ann in item.get("annotations", []):
                symptom_name, answer = ann[0], ann[1]
                if answer.lower() == "yes":
                    idx = self.config.SYMPTOM_MAP.get(symptom_name)
                    if idx is None:
                        idx = self._fuzzy_match(symptom_name)
                    if idx is not None:
                        label_vec[idx] = 1.0

            texts.append(full_text)
            labels.append(label_vec)

        texts  = np.array(texts)
        labels = np.array(labels)

        if skipped > 0:
            print(f"  Skipped {skipped} empty samples")

        print(f"  Valid samples: {len(texts)}")
        print(f"  Label distribution:")
        for i, name in enumerate(self.config.SYMPTOM_NAMES):
            count = int(labels[:, i].sum())
            print(f"    {name}: {count} ({count/len(labels)*100:.1f}%)")
        print(f"  Samples with 0 labels: {int((labels.sum(axis=1) == 0).sum())}")

        return texts, labels

    def _fuzzy_match(self, symptom_name: str):
        name_lower = symptom_name.lower().replace("-", " ")
        keywords = [
            ("little interest",    0),
            ("feeling down",       1),
            ("sleeping",           2),
            ("tired",              3),
            ("appetite",           4),
            ("feeling bad",        5),
            ("concentrat",         6),
            ("moving or speaking", 7),
            ("better off dead",    8),
            ("hurting yourself",   8),
        ]
        for kw, idx in keywords:
            if kw in name_lower:
                return idx
        return None

    def split(self, texts, labels):
        n_symptoms   = labels.sum(axis=1).astype(int)
        strat_labels = np.clip(n_symptoms, 0, 4)

        X_temp, X_test, y_temp, y_test = train_test_split(
            texts, labels,
            test_size=self.config.TEST_SPLIT,
            random_state=self.config.SEED,
            stratify=strat_labels,
        )
        strat_temp = np.clip(y_temp.sum(axis=1).astype(int), 0, 4)
        val_size   = self.config.VAL_SPLIT / (1 - self.config.TEST_SPLIT)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size,
            random_state=self.config.SEED,
            stratify=strat_temp,
        )
        print(f"\nData split: Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test


# ==================== DATASET ====================
class PRIMATEDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, config):
        self.texts     = texts
        self.labels    = labels
        self.config    = config
        self.tokenizer = tokenizer

        phq_enc = tokenizer(
            config.PHQ_DESCRIPTIONS,
            truncation=True,
            padding="max_length",
            max_length=config.PHQ_MAX_LENGTH,
            return_tensors="pt",
        )
        self.phq_input_ids      = phq_enc["input_ids"]
        self.phq_attention_mask = phq_enc["attention_mask"]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        post_enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.config.MAX_LENGTH,
            return_tensors="pt",
        )
        return {
            "post_input_ids":      post_enc["input_ids"].flatten(),
            "post_attention_mask": post_enc["attention_mask"].flatten(),
            "phq_input_ids":       self.phq_input_ids,
            "phq_attention_mask":  self.phq_attention_mask,
            "labels": torch.tensor(self.labels[idx], dtype=torch.float),
        }


# ==================== SELF-GUIDED CROSS-ATTENTION ====================
class SelfGuidedCrossAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout_rate=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout_rate, batch_first=True
        )
        self.norm_sa1 = nn.LayerNorm(hidden_size)
        self.ffn_sa   = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4), nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.norm_sa2 = nn.LayerNorm(hidden_size)

        self.cross_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout_rate, batch_first=True
        )
        self.norm_ca1 = nn.LayerNorm(hidden_size)
        self.ffn_ca   = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4), nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.norm_ca2 = nn.LayerNorm(hidden_size)

    def forward(self, X, Y):
        X_sa, _  = self.self_attn(X, X, X)
        X_tilde  = self.norm_sa1(X + X_sa)
        X_tilde  = self.norm_sa2(X_tilde + self.ffn_sa(X_tilde))
        Z_ca, _  = self.cross_attn(X_tilde, Y, Y)
        Z        = self.norm_ca1(X_tilde + Z_ca)
        Z        = self.norm_ca2(Z + self.ffn_ca(Z))
        return Z


# ==================== MODEL ====================
class SpanPHQPRIMATE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_size = 768

        self.bert    = AutoModel.from_pretrained(config.MODEL_NAME)
        self.dropout = nn.Dropout(config.DROPOUT_RATE)

        self.context_sca = nn.ModuleList([
            SelfGuidedCrossAttention(
                hidden_size, config.SCA_NUM_HEADS, config.DROPOUT_RATE
            ) for _ in range(config.SCA_NUM_BLOCKS)
        ])
        self.symptom_ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Dropout(config.DROPOUT_RATE),
            nn.Linear(hidden_size // 2, 1),
        )

        self.phq_aware_sca = nn.ModuleList([
            SelfGuidedCrossAttention(
                hidden_size, config.SCA_NUM_HEADS, config.DROPOUT_RATE
            ) for _ in range(config.SCA_NUM_BLOCKS)
        ])
        self.projection_ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_RATE),
            nn.Linear(hidden_size, hidden_size),
        )

    def _encode(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state, out.pooler_output

    def forward(self, post_input_ids, post_attention_mask,
                phq_input_ids, phq_attention_mask):
        batch_size = post_input_ids.size(0)

        H_x, _ = self._encode(post_input_ids, post_attention_mask)
        H_x    = self.dropout(H_x)

        phq_ids_flat  = phq_input_ids.view(batch_size * 9, -1)
        phq_mask_flat = phq_attention_mask.view(batch_size * 9, -1)
        _, phq_pooled = self._encode(phq_ids_flat, phq_mask_flat)
        S_q = phq_pooled.view(batch_size, 9, 768)
        S_q = self.dropout(S_q)

        Z_context = S_q
        for sca in self.context_sca:
            Z_context = sca(Z_context, H_x)
        logits = self.symptom_ffn(Z_context).squeeze(-1)

        Z_phq = H_x
        for sca in self.phq_aware_sca:
            Z_phq = sca(Z_phq, S_q)
        z_cls  = Z_phq[:, 0, :]
        z_post = self.projection_ffn(z_cls)

        return logits, z_post


# ==================== LOSS ====================
class SimilarityContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, threshold=0.3):
        super().__init__()
        self.temperature = temperature
        self.threshold   = threshold

    def _jaccard(self, labels):
        intersection = torch.matmul(labels, labels.T)
        row_sum      = labels.sum(dim=1, keepdim=True)
        union        = row_sum + row_sum.T - intersection
        return intersection / (union + 1e-8)

    def forward(self, z, labels):
        z_aug      = torch.cat([z, z.detach()], dim=0)
        labels_aug = torch.cat([labels, labels], dim=0)
        N          = z_aug.size(0)

        z_norm     = F.normalize(z_aug, dim=1)
        sim_matrix = torch.matmul(z_norm, z_norm.T) / self.temperature
        jac_matrix = self._jaccard(labels_aug)

        mask_self     = torch.eye(N, dtype=torch.bool, device=z.device)
        positive_mask = (jac_matrix > self.threshold) & ~mask_self
        sim_excl      = sim_matrix.masked_fill(mask_self, float("-inf"))
        log_denom     = torch.logsumexp(sim_excl, dim=1, keepdim=True)
        log_prob      = sim_matrix - log_denom

        loss, num_valid = torch.tensor(0.0, device=z.device), 0
        for i in range(N):
            pos_idx = positive_mask[i].nonzero(as_tuple=True)[0]
            if len(pos_idx) == 0:
                continue
            jac_w   = jac_matrix[i, pos_idx]
            loss   += -(jac_w * log_prob[i, pos_idx]).sum() / len(pos_idx)
            num_valid += 1
        return loss / max(num_valid, 1)


class SpanPHQLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.alpha = config.ALPHA
        self.bce   = nn.BCEWithLogitsLoss()
        self.scl   = SimilarityContrastiveLoss(
            temperature=config.TEMPERATURE,
            threshold=config.JACCARD_THRESHOLD,
        )

    def forward(self, logits, z_post, labels):
        bce   = self.bce(logits, labels)
        scl   = self.scl(z_post, labels)
        total = (1 - self.alpha) * bce + self.alpha * scl
        return {"total": total, "bce": bce, "scl": scl}


# ==================== EARLY STOPPING ====================
class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4):
        self.patience    = patience
        self.min_delta   = min_delta
        self.counter     = 0
        self.best_score  = None
        self.should_stop = False

    def step(self, val_f1):
        if self.best_score is None:
            self.best_score = val_f1
            print(f"   ES: skor awal F1 = {val_f1:.4f}")
        elif val_f1 > self.best_score + self.min_delta:
            print(f"   ES: F1 naik +{val_f1 - self.best_score:.4f} → {val_f1:.4f}")
            self.best_score = val_f1
            self.counter    = 0
        else:
            self.counter += 1
            print(f"   ES: tidak ada peningkatan ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"   ES: berhenti. Best Val F1: {self.best_score:.4f}")
        return self.should_stop


# ==================== TRAIN / EVALUATE ====================
def train_epoch(model, dataloader, optimizer, scheduler, criterion, config):
    model.train()
    total, bce_sum, scl_sum = 0.0, 0.0, 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(dataloader, desc="Training")):
        post_ids  = batch["post_input_ids"].to(config.DEVICE)
        post_mask = batch["post_attention_mask"].to(config.DEVICE)
        phq_ids   = batch["phq_input_ids"].to(config.DEVICE)
        phq_mask  = batch["phq_attention_mask"].to(config.DEVICE)
        labels    = batch["labels"].to(config.DEVICE)

        logits, z_post = model(post_ids, post_mask, phq_ids, phq_mask)
        loss_dict = criterion(logits, z_post, labels)

        scaled = loss_dict["total"] / config.GRAD_ACCUM_STEPS
        scaled.backward()

        total   += loss_dict["total"].item()
        bce_sum += loss_dict["bce"].item()
        scl_sum += loss_dict["scl"].item()

        if (step + 1) % config.GRAD_ACCUM_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

    remainder = len(dataloader) % config.GRAD_ACCUM_STEPS
    if remainder != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    n = len(dataloader)
    return {"total": total / n, "bce": bce_sum / n, "scl": scl_sum / n}


def evaluate(model, dataloader, criterion, config):
    """
    Metrik sesuai Zhang et al. (2023) Section 5.3.
    Macro/micro/weighted-F1 dihitung pada array 2D (N, 9),
    bukan flatten, sehingga setara dengan cara Zhang menghitungnya.
    """
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            post_ids  = batch["post_input_ids"].to(config.DEVICE)
            post_mask = batch["post_attention_mask"].to(config.DEVICE)
            phq_ids   = batch["phq_input_ids"].to(config.DEVICE)
            phq_mask  = batch["phq_attention_mask"].to(config.DEVICE)
            labels    = batch["labels"].to(config.DEVICE)

            logits, z_post = model(post_ids, post_mask, phq_ids, phq_mask)
            loss_dict = criterion(logits, z_post, labels)
            total_loss += loss_dict["total"].item()

            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    all_preds  = np.array(all_preds)   # (N, 9)
    all_labels = np.array(all_labels)  # (N, 9)

    # Metrik 2D — setara dengan Zhang
    metrics = {
        "macro_f1":    f1_score(all_labels, all_preds,
                                average="macro",    zero_division=0),
        "micro_f1":    f1_score(all_labels, all_preds,
                                average="micro",    zero_division=0),
        "weighted_f1": f1_score(all_labels, all_preds,
                                average="weighted", zero_division=0),
        "accuracy":    accuracy_score(all_labels.flatten(), all_preds.flatten()),
    }

    # Jaccard sample-level
    jac_scores = []
    for i in range(len(all_preds)):
        pred  = all_preds[i].astype(bool)
        true  = all_labels[i].astype(bool)
        union = np.logical_or(pred, true).sum()
        inter = np.logical_and(pred, true).sum()
        jac_scores.append(inter / union if union > 0 else 1.0)
    metrics["jaccard"] = float(np.mean(jac_scores))

    # Hamming Loss
    metrics["hamming_loss"] = float(np.mean(all_preds != all_labels))

    # Per-symptom F1
    metrics["per_symptom"] = {
        config.SYMPTOM_NAMES[i]: round(
            f1_score(all_labels[:, i], all_preds[:, i], zero_division=0), 4
        )
        for i in range(9)
    }

    return total_loss / len(dataloader), metrics


# ==================== MAIN ====================
def main():
    config = Config()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    print("""
╔══════════════════════════════════════════════════════════════╗
║   SpanPHQ — Replikasi PRIMATE (Zhang et al., 2023)           ║
║   Tujuan: Verifikasi implementasi SpanPHQ-Indo               ║
╚══════════════════════════════════════════════════════════════╝
    """)
    print(f"  Run ID       : {config.RUN_ID}")
    print(f"  Device       : {config.DEVICE}")
    print(f"  Micro Batch  : {config.MICRO_BATCH_SIZE}")
    print(f"  Grad Accum   : {config.GRAD_ACCUM_STEPS}")
    print(f"  Efektif Batch: {config.EFFECTIVE_BATCH_SIZE}")
    print(f"  Target Zhang : macro-F1 ≈ 68.84%")

    # Inisialisasi logger
    logger = TrainingLogger(config)

    # Load data
    processor = PRIMATEProcessor(config)
    texts, labels = processor.load(config.DATA_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = processor.split(texts, labels)

    # Tokenizer
    print(f"\nLoading tokenizer: {config.MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    # Dataset & DataLoader
    train_ds = PRIMATEDataset(X_train, y_train, tokenizer, config)
    val_ds   = PRIMATEDataset(X_val,   y_val,   tokenizer, config)
    test_ds  = PRIMATEDataset(X_test,  y_test,  tokenizer, config)

    train_loader = DataLoader(train_ds, batch_size=config.MICRO_BATCH_SIZE,
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=config.MICRO_BATCH_SIZE,
                              shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=config.MICRO_BATCH_SIZE,
                              shuffle=False, num_workers=0)

    # Model
    print(f"\nBuilding SpanPHQ-PRIMATE ({config.SCA_NUM_BLOCKS} SCA blocks)...")
    model = SpanPHQPRIMATE(config)
    model.to(config.DEVICE)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"  Total params: {total_p:,}")

    # Loss, Optimizer, Scheduler
    criterion = SpanPHQLoss(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    updates_per_epoch = len(train_loader) // config.GRAD_ACCUM_STEPS
    total_steps       = updates_per_epoch * config.NUM_EPOCHS
    warmup_steps      = int(total_steps * config.WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_steps
    )
    early_stopping = EarlyStopping(
        patience=config.EARLY_STOPPING_PATIENCE,
        min_delta=1e-4
    )

    # Training Loop
    print(f"\nStarting training (max {config.NUM_EPOCHS} epochs, "
          f"ES patience={config.EARLY_STOPPING_PATIENCE})...")
    best_val_f1   = 0.0
    actual_epochs = 0

    for epoch in range(config.NUM_EPOCHS):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch + 1}/{config.NUM_EPOCHS}")
        print("=" * 60)

        train_losses = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, config
        )
        print(f"Train Loss: {train_losses['total']:.4f} "
              f"(BCE: {train_losses['bce']:.4f} | SCL: {train_losses['scl']:.4f})")

        val_loss, val_metrics = evaluate(model, val_loader, criterion, config)
        print(f"Val Loss      : {val_loss:.4f}")
        print(f"Val Macro-F1  : {val_metrics['macro_f1']:.4f}")
        print(f"Val Micro-F1  : {val_metrics['micro_f1']:.4f}")
        print(f"Val Jaccard   : {val_metrics['jaccard']:.4f}")

        actual_epochs = epoch + 1
        is_best = val_metrics["macro_f1"] > best_val_f1

        if is_best:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "epoch":            epoch,
                    "model_state_dict": model.state_dict(),
                    "val_f1":           best_val_f1,
                },
                os.path.join(config.CHECKPOINT_DIR, "best_spanphq_primate.pt"),
            )
            print(f"Saved best model — Val Macro-F1: {best_val_f1:.4f}")

        # Simpan log epoch ini
        logger.log_epoch(
            epoch=epoch + 1,
            train_losses=train_losses,
            val_loss=val_loss,
            val_metrics=val_metrics,
            is_best=is_best,
        )

        if early_stopping.step(val_metrics["macro_f1"]):
            print(f"\nEarly stopping di epoch {epoch + 1}")
            break

    # Test Evaluation
    print(f"\n{'=' * 60}")
    print(f"Final Test Evaluation — {actual_epochs} epoch")
    print("=" * 60)

    checkpoint = torch.load(
        os.path.join(config.CHECKPOINT_DIR, "best_spanphq_primate.pt"),
        map_location=config.DEVICE,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    _, test_metrics = evaluate(model, test_loader, criterion, config)

    print(f"\n{'=' * 60}")
    print(f"HASIL TEST — SpanPHQ PRIMATE")
    print(f"{'=' * 60}")
    print(f"  Macro-F1     : {test_metrics['macro_f1']:.4f}")
    print(f"  Micro-F1     : {test_metrics['micro_f1']:.4f}")
    print(f"  Weighted-F1  : {test_metrics['weighted_f1']:.4f}")
    print(f"  Jaccard      : {test_metrics['jaccard']:.4f}")
    print(f"  Hamming Loss : {test_metrics['hamming_loss']:.4f}")
    print(f"\n  Per-Symptom F1:")
    for name, val in test_metrics["per_symptom"].items():
        print(f"    {name}: {val:.4f}")

    delta = (test_metrics['macro_f1'] - 0.6884) * 100
    print(f"\n  Zhang PRIMATE  : 68.84%")
    print(f"  Implementasi   : {test_metrics['macro_f1']*100:.2f}%")
    print(f"  Selisih        : {delta:+.2f}%")
    if abs(delta) <= 3.0:
        print(f"  Status: DALAM RENTANG WAJAR (±3%) — implementasi valid")
    elif abs(delta) <= 5.0:
        print(f"  Status: MENDEKATI (±5%) — mungkin karena perbedaan evaluasi")
    else:
        print(f"  Status: PERLU DICERMATI — selisih >5%")

    # Finalisasi log
    logger.finalize(test_metrics, actual_epochs, best_val_f1)

    # Simpan hasil JSON lengkap
    results = {
        "run_id":   config.RUN_ID,
        "model":    "SpanPHQ-PRIMATE",
        "purpose":  "Verifikasi implementasi SpanPHQ-Indo",
        "reference": "Zhang et al. (2023), IPM 60:103417",
        "deviasi_dari_zhang": {
            "evaluasi":        "single split (bukan 10-fold CV)",
            "pos_weight":      "tidak digunakan — sama dengan Zhang",
            "encoder":         "bert-base-uncased — sama dengan Zhang",
            "sca_blocks":      f"{config.SCA_NUM_BLOCKS} — sama dengan Zhang PRIMATE",
            "phq_descriptions":"Bahasa Inggris — sama dengan Zhang",
            "micro_batch":     f"{config.MICRO_BATCH_SIZE} (efektif {config.EFFECTIVE_BATCH_SIZE})",
        },
        "zhang_primate": {
            "macro_f1": 0.6884, "micro_f1": 0.7592,
            "weighted_f1": 0.7665, "jaccard": 0.6382, "hamming_loss": 0.1832,
        },
        "training_info": {
            "actual_epochs": actual_epochs,
            "best_val_f1":   float(best_val_f1),
            "early_stopped": actual_epochs < config.NUM_EPOCHS,
        },
        "test_metrics": test_metrics,
        "log_files": {
            "json": logger.json_path,
            "csv":  logger.csv_path,
            "txt":  logger.txt_path,
        },
    }

    out_path = os.path.join(config.OUTPUT_DIR, f"results_{config.RUN_ID}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nHasil disimpan di: {out_path}")


if __name__ == "__main__":
    main()