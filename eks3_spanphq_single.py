"""
Eksperimen 3 — SpanPHQ-Indo Single-task PHQ-9
==============================================
Adaptasi SpanPHQ (Zhang et al., 2023) untuk Bahasa Indonesia.
Encoder: IndoBERT, PHQ descriptions: Bahasa Indonesia.
SCA blocks: 2 (optimal untuk teks pendek, sesuai Zhang Section 6.3).

Metrik PHQ-9: array 2D (N,9) — setara dengan Zhang et al. (2023).
Log training: disimpan ke CSV, JSON, dan TXT setiap epoch.

STANDALONE — tidak bergantung pada shared_utils.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModel,
    get_linear_schedule_with_warmup, logging,
)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import json, os, csv, warnings
from datetime import datetime
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.set_verbosity_error()


# ==================== KONFIGURASI ====================
class Config:
    MODEL_NAME       = "indolem/indobert-base-uncased"
    MAX_LENGTH       = 128
    PHQ_MAX_LENGTH   = 64
    MICRO_BATCH_SIZE = 4
    GRAD_ACCUM_STEPS = 8        # efektif batch = 4 x 8 = 32
    LEARNING_RATE    = 2e-5
    NUM_EPOCHS       = 50
    WARMUP_RATIO     = 0.1
    WEIGHT_DECAY     = 0.01
    DROPOUT_RATE     = 0.1
    EARLY_STOPPING_PATIENCE = 8
    TEST_SPLIT = 0.15
    VAL_SPLIT  = 0.15
    SEED       = 42
    SCA_NUM_HEADS     = 4
    SCA_NUM_BLOCKS    = 2
    TEMPERATURE       = 0.07
    JACCARD_THRESHOLD = 0.3
    ALPHA             = 0.3    # Loss = (1-alpha)*BCE + alpha*SCL

    PHQ_DESCRIPTIONS = [
        "Kurang tertarik atau kurang suka dalam melakukan apapun",
        "Merasa murung, pilu, atau putus asa",
        "Sulit untuk tidur atau bertahan tidur, atau terlalu banyak tidur",
        "Merasa lelah atau kurang bertenaga",
        "Kurang nafsu makan atau makan terlalu banyak",
        (
            "Merasa buruk akan diri sendiri atau merasa bahwa anda adalah orang "
            "yang gagal atau telah mengecewakan diri sendiri atau keluarga anda"
        ),
        (
            "Sulit berkonsentrasi pada sesuatu, misalnya membaca koran "
            "atau menonton televisi"
        ),
        (
            "Bergerak atau berbicara sangat lambat sehingga orang lain "
            "memperhatikannya, atau sebaliknya sedemikian resah dan gelisah "
            "sehingga anda bergerak jauh lebih banyak dari biasanya"
        ),
        (
            "Memikirkan bahwa anda lebih baik mati atau melukai diri anda "
            "sendiri dengan sesuatu cara"
        ),
    ]

    SYMPTOM_NAMES = [
        "Q1 Kurang Minat", "Q2 Murung", "Q3 Gangguan Tidur",
        "Q4 Kurang Energi", "Q5 Gangguan Makan", "Q6 Rendah Diri",
        "Q7 Konsentrasi", "Q8 Psikomotor", "Q9 Ideasi Bunuh Diri",
    ]

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")

    DATA_PATH      = "data/processed/unified_dataset_v2.csv"
    CHECKPOINT_DIR = "checkpoints_eks3_ep50"
    OUTPUT_DIR     = "outputs_eks3_ep50"
    LOG_DIR        = "logs_eks3_ep50"

    def __init__(self):
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)
        self.EFFECTIVE_BATCH_SIZE = self.MICRO_BATCH_SIZE * self.GRAD_ACCUM_STEPS
        self.RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")


# ==================== TRAINING LOGGER ====================
class TrainingLogger:
    def __init__(self, config):
        self.run_id  = config.RUN_ID
        self.log_dir = config.LOG_DIR
        self.history = []

        self.json_path = os.path.join(
            self.log_dir, f"Eks3_SpanPHQ_Single_{self.run_id}.json")
        self.csv_path  = os.path.join(
            self.log_dir, f"Eks3_SpanPHQ_Single_{self.run_id}.csv")
        self.txt_path  = os.path.join(
            self.log_dir, f"Eks3_SpanPHQ_Single_{self.run_id}.txt")

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "Epoch", "Train Loss", "BCE Loss", "SCL Loss",
                "Val Loss", "Val Macro-F1", "Val Micro-F1",
                "Val Jaccard", "Best?",
            ])

        with open(self.txt_path, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("TRAINING LOG -- Eks3: SpanPHQ-Indo Single-task\n")
            f.write(f"Run ID    : {self.run_id}\n")
            f.write(f"Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Encoder   : {config.MODEL_NAME}\n")
            f.write(f"Batch     : micro={config.MICRO_BATCH_SIZE}, "
                    f"accum={config.GRAD_ACCUM_STEPS}, "
                    f"efektif={config.EFFECTIVE_BATCH_SIZE}\n")
            f.write(f"SCA blocks: {config.SCA_NUM_BLOCKS}\n")
            f.write(f"Alpha     : {config.ALPHA} (BCE/SCL)\n")
            f.write("=" * 80 + "\n\n")

        print(f"Log disimpan di: {self.log_dir}/")
        print(f"  TXT : {self.txt_path}")
        print(f"  CSV : {self.csv_path}")

    def log_epoch(self, epoch, train_losses, val_loss, val_metrics, is_best):
        record = {
            "epoch":        epoch,
            "train_loss":   round(train_losses["total"], 4),
            "train_bce":    round(train_losses["bce"],   4),
            "train_scl":    round(train_losses["scl"],   4),
            "val_loss":     round(val_loss,               4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "val_micro_f1": round(val_metrics["micro_f1"], 4),
            "val_jaccard":  round(val_metrics["jaccard"],  4),
            "is_best":      is_best,
        }
        self.history.append(record)

        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump({"experiment": "Eks3_SpanPHQ_Single",
                       "run_id": self.run_id,
                       "history": self.history}, f, indent=2)

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, record["train_loss"], record["train_bce"],
                record["train_scl"], record["val_loss"],
                record["val_macro_f1"], record["val_micro_f1"],
                record["val_jaccard"], "BEST" if is_best else "",
            ])

        with open(self.txt_path, "a", encoding="utf-8") as f:
            if epoch == 1:
                f.write(
                    f"{'Epoch':>6} | {'Train':>8} | {'BCE':>8} | {'SCL':>8} | "
                    f"{'ValLoss':>8} | {'MacroF1':>8} | {'Jaccard':>7} | Best\n"
                )
                f.write("-" * 80 + "\n")
            best_mark = " <- BEST" if is_best else ""
            f.write(
                f"{epoch:>6} | {record['train_loss']:>8.4f} | "
                f"{record['train_bce']:>8.4f} | {record['train_scl']:>8.4f} | "
                f"{record['val_loss']:>8.4f} | {record['val_macro_f1']:>8.4f} | "
                f"{record['val_jaccard']:>7.4f} |{best_mark}\n"
            )

    def finalize(self, test_metrics, actual_epochs, best_val_f1):
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 80 + "\n")
            f.write("HASIL TEST AKHIR\n")
            f.write(f"  Epoch selesai : {actual_epochs}\n")
            f.write(f"  Best Val F1   : {best_val_f1:.4f}\n\n")
            for k in ["macro_f1", "micro_f1", "weighted_f1", "jaccard", "hamming_loss"]:
                f.write(f"  {k:<20} {test_metrics[k]:>10.4f}\n")
            f.write("\n  Per-Indikator F1:\n")
            for name, v in test_metrics["per_indicator"].items():
                f.write(f"    {name}: F1={v['f1']:.4f} "
                        f"P={v['precision']:.4f} R={v['recall']:.4f} "
                        f"N={v['support']}\n")
            f.write("=" * 80 + "\n")
        print(f"Log final: {self.txt_path}")


# ==================== METRIK ====================
def compute_phq9_metrics(all_labels, all_preds, symptom_names):
    """
    Metrik PHQ-9 sesuai Zhang et al. (2023) Section 5.3.
    Macro/micro/weighted-F1 dihitung pada array 2D (N,9), bukan flatten.
    """
    metrics = {
        "macro_f1":    f1_score(all_labels, all_preds,
                                average="macro",    zero_division=0),
        "micro_f1":    f1_score(all_labels, all_preds,
                                average="micro",    zero_division=0),
        "weighted_f1": f1_score(all_labels, all_preds,
                                average="weighted", zero_division=0),
        "accuracy":    accuracy_score(
                                all_labels.flatten(), all_preds.flatten()),
    }
    jac = []
    for i in range(len(all_preds)):
        p = all_preds[i].astype(bool)
        t = all_labels[i].astype(bool)
        u = np.logical_or(p, t).sum()
        jac.append(np.logical_and(p, t).sum() / u if u > 0 else 1.0)
    metrics["jaccard"]      = float(np.mean(jac))
    metrics["hamming_loss"] = float(np.mean(all_preds != all_labels))
    metrics["per_indicator"] = {}
    for i, name in enumerate(symptom_names):
        metrics["per_indicator"][name] = {
            "f1":        round(f1_score(all_labels[:,i], all_preds[:,i],
                                        zero_division=0), 4),
            "precision": round(precision_score(all_labels[:,i], all_preds[:,i],
                                               zero_division=0), 4),
            "recall":    round(recall_score(all_labels[:,i], all_preds[:,i],
                                            zero_division=0), 4),
            "support":   int(all_labels[:,i].sum()),
        }
    return metrics


# ==================== EARLY STOPPING ====================
class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.counter, self.best_score, self.should_stop = 0, None, False

    def step(self, val_f1):
        if self.best_score is None:
            self.best_score = val_f1
            print(f"   ES: skor awal = {val_f1:.4f}")
        elif val_f1 > self.best_score + self.min_delta:
            print(f"   ES: naik +{val_f1-self.best_score:.4f} -> {val_f1:.4f}")
            self.best_score, self.counter = val_f1, 0
        else:
            self.counter += 1
            print(f"   ES: tidak ada peningkatan ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"   ES: berhenti. Best = {self.best_score:.4f}")
        return self.should_stop


# ==================== DATASET ====================
class SpanPHQDataset(Dataset):
    def __init__(self, texts, phq9_labels, tokenizer, config):
        self.texts       = texts
        self.phq9_labels = phq9_labels
        self.tokenizer   = tokenizer
        self.config      = config
        phq_enc = tokenizer(
            config.PHQ_DESCRIPTIONS, truncation=True,
            padding="max_length", max_length=config.PHQ_MAX_LENGTH,
            return_tensors="pt",
        )
        self.phq_input_ids      = phq_enc["input_ids"]
        self.phq_attention_mask = phq_enc["attention_mask"]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]), truncation=True, padding="max_length",
            max_length=self.config.MAX_LENGTH, return_tensors="pt",
        )
        return {
            "post_input_ids":      enc["input_ids"].flatten(),
            "post_attention_mask": enc["attention_mask"].flatten(),
            "phq_input_ids":       self.phq_input_ids,
            "phq_attention_mask":  self.phq_attention_mask,
            "phq9_labels": torch.tensor(
                self.phq9_labels[idx], dtype=torch.float),
        }


# ==================== MODEL ====================
class SelfGuidedCrossAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout_rate=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout_rate, batch_first=True)
        self.norm_sa1  = nn.LayerNorm(hidden_size)
        self.ffn_sa    = nn.Sequential(
            nn.Linear(hidden_size, hidden_size*4), nn.ReLU(),
            nn.Dropout(dropout_rate), nn.Linear(hidden_size*4, hidden_size))
        self.norm_sa2  = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout_rate, batch_first=True)
        self.norm_ca1  = nn.LayerNorm(hidden_size)
        self.ffn_ca    = nn.Sequential(
            nn.Linear(hidden_size, hidden_size*4), nn.ReLU(),
            nn.Dropout(dropout_rate), nn.Linear(hidden_size*4, hidden_size))
        self.norm_ca2  = nn.LayerNorm(hidden_size)

    def forward(self, X, Y):
        X_sa, _ = self.self_attn(X, X, X)
        X_t     = self.norm_sa1(X + X_sa)
        X_t     = self.norm_sa2(X_t + self.ffn_sa(X_t))
        Z_ca, _ = self.cross_attn(X_t, Y, Y)
        Z       = self.norm_ca1(X_t + Z_ca)
        return self.norm_ca2(Z + self.ffn_ca(Z))


class SpanPHQIndo(nn.Module):
    def __init__(self, config):
        super().__init__()
        H = 768
        self.bert    = AutoModel.from_pretrained(config.MODEL_NAME)
        self.dropout = nn.Dropout(config.DROPOUT_RATE)
        self.context_sca = nn.ModuleList([
            SelfGuidedCrossAttention(H, config.SCA_NUM_HEADS, config.DROPOUT_RATE)
            for _ in range(config.SCA_NUM_BLOCKS)
        ])
        self.symptom_ffn = nn.Sequential(
            nn.Linear(H, H//2), nn.Tanh(),
            nn.Dropout(config.DROPOUT_RATE), nn.Linear(H//2, 1))
        self.phq_aware_sca = nn.ModuleList([
            SelfGuidedCrossAttention(H, config.SCA_NUM_HEADS, config.DROPOUT_RATE)
            for _ in range(config.SCA_NUM_BLOCKS)
        ])
        self.projection_ffn = nn.Sequential(
            nn.Linear(H, H), nn.ReLU(),
            nn.Dropout(config.DROPOUT_RATE), nn.Linear(H, H))

    def _encode(self, ids, mask):
        out = self.bert(input_ids=ids, attention_mask=mask)
        return out.last_hidden_state, out.pooler_output

    def forward(self, post_ids, post_mask, phq_ids, phq_mask):
        B = post_ids.size(0)
        H_x, _   = self._encode(post_ids, post_mask)
        H_x      = self.dropout(H_x)
        _, phq_p = self._encode(phq_ids.view(B*9,-1), phq_mask.view(B*9,-1))
        S_q      = self.dropout(phq_p.view(B, 9, 768))
        Z = S_q
        for sca in self.context_sca:
            Z = sca(Z, H_x)
        logits = self.symptom_ffn(Z).squeeze(-1)
        Z2 = H_x
        for sca in self.phq_aware_sca:
            Z2 = sca(Z2, S_q)
        z_post = self.projection_ffn(Z2[:, 0, :])
        return logits, z_post


# ==================== LOSS ====================
class SimilarityContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, threshold=0.3):
        super().__init__()
        self.temperature = temperature
        self.threshold   = threshold

    def _jaccard(self, labels):
        inter = torch.matmul(labels, labels.T)
        rs    = labels.sum(dim=1, keepdim=True)
        union = rs + rs.T - inter
        return inter / (union + 1e-8)

    def forward(self, z, labels):
        z_aug      = torch.cat([z, z.detach()], dim=0)
        labels_aug = torch.cat([labels, labels], dim=0)
        N          = z_aug.size(0)
        z_norm     = F.normalize(z_aug, dim=1)
        sim_matrix = torch.matmul(z_norm, z_norm.T) / self.temperature
        jac_matrix = self._jaccard(labels_aug)
        mask_self  = torch.eye(N, dtype=torch.bool, device=z.device)
        pos_mask   = (jac_matrix > self.threshold) & ~mask_self
        sim_excl   = sim_matrix.masked_fill(mask_self, float("-inf"))
        log_denom  = torch.logsumexp(sim_excl, dim=1, keepdim=True)
        log_prob   = sim_matrix - log_denom
        loss, nv   = torch.tensor(0.0, device=z.device), 0
        for i in range(N):
            pos_idx = pos_mask[i].nonzero(as_tuple=True)[0]
            if len(pos_idx) == 0:
                continue
            jac_w = jac_matrix[i, pos_idx]
            loss += -(jac_w * log_prob[i, pos_idx]).sum() / len(pos_idx)
            nv   += 1
        return loss / max(nv, 1)


class SpanPHQLoss(nn.Module):
    def __init__(self, config, pos_weight=None):
        super().__init__()
        self.alpha = config.ALPHA
        self.bce   = (nn.BCEWithLogitsLoss(pos_weight=pos_weight)
                      if pos_weight is not None else nn.BCEWithLogitsLoss())
        self.scl   = SimilarityContrastiveLoss(
            config.TEMPERATURE, config.JACCARD_THRESHOLD)

    def forward(self, logits, z_post, labels):
        bce   = self.bce(logits, labels)
        scl   = self.scl(z_post, labels)
        total = (1 - self.alpha) * bce + self.alpha * scl
        return {"total": total, "bce": bce, "scl": scl}


# ==================== DATA PROCESSOR ====================
class DataProcessor:
    def __init__(self, config):
        self.config = config

    def load(self, path):
        df = pd.read_csv(path)
        df["text"]     = df["text"].fillna("")
        df["phq9"]     = df["phq9"].fillna("NONE")
        df["severity"] = df["severity"].fillna("LOW")
        print(f"Total sampel: {len(df)}")

        phq9 = np.zeros((len(df), 9))
        for i, val in enumerate(df["phq9"].values):
            if pd.notna(val) and val != "NONE":
                for ind in str(val).replace(" ", "").split(","):
                    if ind.startswith("Q") and len(ind) == 2:
                        try:
                            idx = int(ind[1]) - 1
                            if 0 <= idx < 9:
                                phq9[i, idx] = 1
                        except ValueError:
                            pass

        X, y_sev = df["text"].values, df["severity"].values
        X_tmp, X_test, p_tmp, p_test, s_tmp, _ = train_test_split(
            X, phq9, y_sev,
            test_size=self.config.TEST_SPLIT,
            random_state=self.config.SEED,
            stratify=y_sev,
        )
        val_sz = self.config.VAL_SPLIT / (1 - self.config.TEST_SPLIT)
        X_train, X_val, p_train, p_val = train_test_split(
            X_tmp, p_tmp,
            test_size=val_sz,
            random_state=self.config.SEED,
            stratify=s_tmp,
        )
        print(f"Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

        pos = p_train.sum(axis=0)
        neg = len(p_train) - pos
        self.pos_weight = (neg / (pos + 1e-6)).astype(np.float32)
        return (X_train, p_train), (X_val, p_val), (X_test, p_test)


# ==================== TRAIN / EVALUATE ====================
def train_epoch(model, loader, optimizer, scheduler, criterion, config):
    model.train()
    total, bce_sum, scl_sum = 0.0, 0.0, 0.0
    optimizer.zero_grad()
    for step, batch in enumerate(tqdm(loader, desc="Training")):
        post_ids  = batch["post_input_ids"].to(config.DEVICE)
        post_mask = batch["post_attention_mask"].to(config.DEVICE)
        phq_ids   = batch["phq_input_ids"].to(config.DEVICE)
        phq_mask  = batch["phq_attention_mask"].to(config.DEVICE)
        labels    = batch["phq9_labels"].to(config.DEVICE)
        logits, z = model(post_ids, post_mask, phq_ids, phq_mask)
        ld = criterion(logits, z, labels)
        (ld["total"] / config.GRAD_ACCUM_STEPS).backward()
        total   += ld["total"].item()
        bce_sum += ld["bce"].item()
        scl_sum += ld["scl"].item()
        if (step + 1) % config.GRAD_ACCUM_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    rem = len(loader) % config.GRAD_ACCUM_STEPS
    if rem:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
    n = len(loader)
    return {"total": total/n, "bce": bce_sum/n, "scl": scl_sum/n}


def evaluate(model, loader, criterion, config):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            post_ids  = batch["post_input_ids"].to(config.DEVICE)
            post_mask = batch["post_attention_mask"].to(config.DEVICE)
            phq_ids   = batch["phq_input_ids"].to(config.DEVICE)
            phq_mask  = batch["phq_attention_mask"].to(config.DEVICE)
            labels    = batch["phq9_labels"].to(config.DEVICE)
            logits, z = model(post_ids, post_mask, phq_ids, phq_mask)
            ld = criterion(logits, z, labels)
            total_loss += ld["total"].item()
            all_preds.extend((torch.sigmoid(logits) > 0.5).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    metrics    = compute_phq9_metrics(all_labels, all_preds, config.SYMPTOM_NAMES)
    return total_loss / len(loader), metrics


# ==================== MAIN ====================
def main():
    config = Config()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    print("""
============================================================
  Eksperimen 3 -- SpanPHQ-Indo Single-task PHQ-9
  Metrik: 2D array (N,9) sesuai Zhang et al. (2023)
============================================================
    """)
    print(f"  Device         : {config.DEVICE}")
    print(f"  Run ID         : {config.RUN_ID}")
    print(f"  Efektif Batch  : {config.EFFECTIVE_BATCH_SIZE}")
    print(f"  SCA blocks     : {config.SCA_NUM_BLOCKS}")

    logger = TrainingLogger(config)

    # Data
    processor = DataProcessor(config)
    (X_tr,p_tr),(X_vl,p_vl),(X_ts,p_ts) = processor.load(config.DATA_PATH)

    # Tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    # Datasets
    tr_ds = SpanPHQDataset(X_tr, p_tr, tokenizer, config)
    vl_ds = SpanPHQDataset(X_vl, p_vl, tokenizer, config)
    ts_ds = SpanPHQDataset(X_ts, p_ts, tokenizer, config)
    tr_ld = DataLoader(tr_ds, batch_size=config.MICRO_BATCH_SIZE,
                       shuffle=True, num_workers=0)
    vl_ld = DataLoader(vl_ds, batch_size=config.MICRO_BATCH_SIZE,
                       shuffle=False, num_workers=0)
    ts_ld = DataLoader(ts_ds, batch_size=config.MICRO_BATCH_SIZE,
                       shuffle=False, num_workers=0)

    # Model
    print("\nBuilding SpanPHQ-Indo...")
    model = SpanPHQIndo(config).to(config.DEVICE)
    print(f"  Total params: {sum(p.numel() for p in model.parameters()):,}")

    # Loss
    pos_w     = torch.tensor(processor.pos_weight, device=config.DEVICE)
    criterion = SpanPHQLoss(config, pos_weight=pos_w)

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    upd = len(tr_ld) // config.GRAD_ACCUM_STEPS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(upd * config.NUM_EPOCHS * config.WARMUP_RATIO),
        upd * config.NUM_EPOCHS,
    )
    es = EarlyStopping(config.EARLY_STOPPING_PATIENCE)

    # Training loop
    print(f"\nStarting training (max {config.NUM_EPOCHS} epochs, "
          f"ES patience={config.EARLY_STOPPING_PATIENCE})...")
    best_val_f1, actual_ep = 0.0, 0

    for epoch in range(config.NUM_EPOCHS):
        print(f"\n{'='*60}\nEpoch {epoch+1}/{config.NUM_EPOCHS}\n{'='*60}")

        tr_info = train_epoch(
            model, tr_ld, optimizer, scheduler, criterion, config)
        print(f"Train Loss : {tr_info['total']:.4f}  "
              f"(BCE: {tr_info['bce']:.4f} | SCL: {tr_info['scl']:.4f})")

        val_loss, val_met = evaluate(model, vl_ld, criterion, config)
        print(f"Val Loss      : {val_loss:.4f}")
        print(f"Val Macro-F1  : {val_met['macro_f1']:.4f}")
        print(f"Val Micro-F1  : {val_met['micro_f1']:.4f}")
        print(f"Val Jaccard   : {val_met['jaccard']:.4f}")

        actual_ep = epoch + 1
        is_best   = val_met["macro_f1"] > best_val_f1

        if is_best:
            best_val_f1 = val_met["macro_f1"]
            torch.save({
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "val_f1":           best_val_f1,
            }, os.path.join(config.CHECKPOINT_DIR, "best_eks3_ep50.pt"))
            print(f"Saved best model -- Val Macro-F1: {best_val_f1:.4f}")

        logger.log_epoch(epoch+1, tr_info, val_loss, val_met, is_best)

        if es.step(val_met["macro_f1"]):
            print(f"\nEarly stopping di epoch {epoch+1}")
            break

    # Test evaluation
    print(f"\n{'='*60}\nFinal Test Evaluation -- {actual_ep} epoch\n{'='*60}")
    ckpt = torch.load(
        os.path.join(config.CHECKPOINT_DIR, "best_eks3_ep50.pt"),
        map_location=config.DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    _, test_met = evaluate(model, ts_ld, criterion, config)

    print(f"\n{'='*60}\nHASIL TEST -- Eks3: SpanPHQ Single-task\n{'='*60}")
    print(f"  Macro-F1     : {test_met['macro_f1']:.4f}")
    print(f"  Micro-F1     : {test_met['micro_f1']:.4f}")
    print(f"  Weighted-F1  : {test_met['weighted_f1']:.4f}")
    print(f"  Jaccard      : {test_met['jaccard']:.4f}")
    print(f"  Hamming Loss : {test_met['hamming_loss']:.4f}")
    print(f"\n  Per-Indikator F1:")
    print(f"  {'Indikator':<30} {'F1':>8} {'Precision':>10} "
          f"{'Recall':>8} {'Support':>8}")
    print(f"  {'-'*66}")
    for name, v in test_met["per_indicator"].items():
        print(f"  {name:<30} {v['f1']:>8.4f} {v['precision']:>10.4f} "
              f"{v['recall']:>8.4f} {v['support']:>8}")

    logger.finalize(test_met, actual_ep, best_val_f1)

    out = {
        "experiment":    "Eks3_SpanPHQ_Single",
        "run_id":        config.RUN_ID,
        "best_val_f1":   float(best_val_f1),
        "actual_epochs": actual_ep,
        "test_metrics":  test_met,
    }
    out_path = os.path.join(
        config.OUTPUT_DIR, f"results_eks3_{config.RUN_ID}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nHasil disimpan: {out_path}")


if __name__ == "__main__":
    main()