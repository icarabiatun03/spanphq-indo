

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup, logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm
import json, os, warnings
from shared_utils import SingleTaskLogger, compute_phq9_metrics

warnings.filterwarnings("ignore")
logging.set_verbosity_error()


class Config:
    MODEL_NAME   = "indolem/indobert-base-uncased"
    MAX_LENGTH   = 128
    MICRO_BATCH_SIZE = 4
    GRAD_ACCUM_STEPS = 8    # efektif = 32
    LEARNING_RATE    = 2e-5
    NUM_EPOCHS       = 50
    WARMUP_RATIO     = 0.1
    WEIGHT_DECAY     = 0.01
    DROPOUT_RATE     = 0.1
    EARLY_STOPPING_PATIENCE = 8
    TEST_SPLIT = 0.15
    VAL_SPLIT  = 0.15
    SEED       = 42

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")

    DATA_PATH      = "data/processed/unified_dataset_v2.csv"
    CHECKPOINT_DIR = "checkpoints_eks1"
    OUTPUT_DIR     = "outputs_eks1"
    LOG_DIR        = "logs_eks1"

    def __init__(self):
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        self.EFFECTIVE_BATCH_SIZE = self.MICRO_BATCH_SIZE * self.GRAD_ACCUM_STEPS


class PHQ9Dataset(Dataset):
    def __init__(self, texts, labels, tokenizer, config):
        self.texts, self.labels, self.tokenizer, self.config = texts, labels, tokenizer, config

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]), truncation=True, padding="max_length",
            max_length=self.config.MAX_LENGTH, return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].flatten(),
            "attention_mask": enc["attention_mask"].flatten(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float),
        }


class IndoBERTSingle(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bert    = AutoModel.from_pretrained(config.MODEL_NAME)
        self.dropout = nn.Dropout(config.DROPOUT_RATE)
        self.classifier = nn.Sequential(
            nn.Linear(768, 384), nn.ReLU(), nn.Dropout(config.DROPOUT_RATE),
            nn.Linear(384, 9),
        )

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(out.pooler_output))


class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.counter, self.best_score, self.should_stop = 0, None, False

    def step(self, val_f1):
        if self.best_score is None:
            self.best_score = val_f1
            print(f"   ES: skor awal = {val_f1:.4f}")
        elif val_f1 > self.best_score + self.min_delta:
            print(f"   ES: naik +{val_f1-self.best_score:.4f} → {val_f1:.4f}")
            self.best_score, self.counter = val_f1, 0
        else:
            self.counter += 1
            print(f"   ES: tidak ada peningkatan ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"   ES: berhenti. Best = {self.best_score:.4f}")
        return self.should_stop


def load_data(config):
    df = pd.read_csv(config.DATA_PATH)
    df["text"]     = df["text"].fillna("")
    df["phq9"]     = df["phq9"].fillna("NONE")
    df["severity"] = df["severity"].fillna("LOW")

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
        X, phq9, y_sev, test_size=config.TEST_SPLIT,
        random_state=config.SEED, stratify=y_sev
    )
    val_size = config.VAL_SPLIT / (1 - config.TEST_SPLIT)
    X_train, X_val, p_train, p_val = train_test_split(
        X_tmp, p_tmp, test_size=val_size,
        random_state=config.SEED, stratify=s_tmp
    )
    print(f"Split: Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

    pos = p_train.sum(axis=0)
    neg = len(p_train) - pos
    pos_weight = (neg / (pos + 1e-6)).astype(np.float32)
    return (X_train, p_train), (X_val, p_val), (X_test, p_test), pos_weight


def train_epoch(model, loader, optimizer, scheduler, criterion, config):
    model.train()
    total = 0.0
    optimizer.zero_grad()
    for step, batch in enumerate(tqdm(loader, desc="Training")):
        ids  = batch["input_ids"].to(config.DEVICE)
        mask = batch["attention_mask"].to(config.DEVICE)
        lbl  = batch["labels"].to(config.DEVICE)
        loss = criterion(model(ids, mask), lbl)
        (loss / config.GRAD_ACCUM_STEPS).backward()
        total += loss.item()
        if (step + 1) % config.GRAD_ACCUM_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
    rem = len(loader) % config.GRAD_ACCUM_STEPS
    if rem:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad()
    return {"total": total / len(loader)}


def evaluate(model, loader, criterion, config):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            ids  = batch["input_ids"].to(config.DEVICE)
            mask = batch["attention_mask"].to(config.DEVICE)
            lbl  = batch["labels"].to(config.DEVICE)
            logits = model(ids, mask)
            total_loss += criterion(logits, lbl).item()
            all_preds.extend((torch.sigmoid(logits) > 0.5).cpu().numpy())
            all_labels.extend(lbl.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    metrics    = compute_phq9_metrics(all_labels, all_preds)
    return total_loss / len(loader), metrics


def main():
    config = Config()
    torch.manual_seed(config.SEED); np.random.seed(config.SEED)

    print("=" * 60)
    print("Eksperimen 1 — IndoBERT Single-task PHQ-9")
    print("=" * 60)

    logger = SingleTaskLogger("Eks1_IndoBERT_Single", config.LOG_DIR, config)

    (X_tr, y_tr), (X_vl, y_vl), (X_ts, y_ts), pos_w = load_data(config)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    tr_ds = PHQ9Dataset(X_tr, y_tr, tokenizer, config)
    vl_ds = PHQ9Dataset(X_vl, y_vl, tokenizer, config)
    ts_ds = PHQ9Dataset(X_ts, y_ts, tokenizer, config)
    tr_ld = DataLoader(tr_ds, batch_size=config.MICRO_BATCH_SIZE, shuffle=True,  num_workers=0)
    vl_ld = DataLoader(vl_ds, batch_size=config.MICRO_BATCH_SIZE, shuffle=False, num_workers=0)
    ts_ld = DataLoader(ts_ds, batch_size=config.MICRO_BATCH_SIZE, shuffle=False, num_workers=0)

    model = IndoBERTSingle(config).to(config.DEVICE)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_w, device=config.DEVICE)
    )
    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=config.LEARNING_RATE,
                                   weight_decay=config.WEIGHT_DECAY)
    upd = len(tr_ld) // config.GRAD_ACCUM_STEPS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(upd * config.NUM_EPOCHS * config.WARMUP_RATIO),
        upd * config.NUM_EPOCHS
    )
    es = EarlyStopping(config.EARLY_STOPPING_PATIENCE)

    best_f1, actual_ep = 0.0, 0
    for ep in range(config.NUM_EPOCHS):
        print(f"\n{'='*50}\nEpoch {ep+1}/{config.NUM_EPOCHS}\n{'='*50}")
        tr_info = train_epoch(model, tr_ld, optimizer, scheduler, criterion, config)
        print(f"Train Loss: {tr_info['total']:.4f}")

        val_loss, val_met = evaluate(model, vl_ld, criterion, config)
        print(f"Val Loss    : {val_loss:.4f}")
        print(f"Val Macro-F1: {val_met['macro_f1']:.4f}")
        print(f"Val Jaccard : {val_met['jaccard']:.4f}")

        actual_ep = ep + 1
        is_best   = val_met["macro_f1"] > best_f1
        if is_best:
            best_f1 = val_met["macro_f1"]
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(),
                        "val_f1": best_f1},
                       os.path.join(config.CHECKPOINT_DIR, "best_eks1.pt"))
            print(f"Best model saved — Val Macro-F1: {best_f1:.4f}")

        val_metrics_fmt = {"phq9": val_met}
        logger.log_epoch(ep+1, tr_info["total"], val_loss, val_metrics_fmt, is_best)

        if es.step(val_met["macro_f1"]):
            print(f"Early stopping di epoch {ep+1}")
            break

    # Test
    ckpt = torch.load(os.path.join(config.CHECKPOINT_DIR, "best_eks1.pt"),
                      map_location=config.DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    _, test_met = evaluate(model, ts_ld, criterion, config)

    print(f"\n{'='*60}\nHASIL TEST — Eks1 IndoBERT Single-task\n{'='*60}")
    print(f"  Macro-F1    : {test_met['macro_f1']:.4f}")
    print(f"  Micro-F1    : {test_met['micro_f1']:.4f}")
    print(f"  Weighted-F1 : {test_met['weighted_f1']:.4f}")
    print(f"  Jaccard     : {test_met['jaccard']:.4f}")
    print(f"  Hamming Loss: {test_met['hamming_loss']:.4f}")
    print(f"  Per-Indikator:")
    for k, v in test_met["per_indicator"].items():
        print(f"    {k}: {v:.4f}")
        

    logger.finalize({"phq9": test_met}, actual_ep, best_f1)
    out = {"experiment": "Eks1_IndoBERT_Single",
           "test_metrics": test_met, "best_val_f1": float(best_f1),
           "actual_epochs": actual_ep}
    with open(os.path.join(config.OUTPUT_DIR, "results_eks1.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()