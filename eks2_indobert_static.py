

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModel,
    get_linear_schedule_with_warmup, logging,
)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import json, os, csv, warnings
from datetime import datetime
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.set_verbosity_error()

import os as _os
_os.environ["TRANSFORMERS_OFFLINE"] = "0"
_os.environ["HF_DATASETS_OFFLINE"]  = "0"
try:
    import transformers.safetensors_conversion as _sc
    _sc.auto_conversion = lambda *a, **kw: None
except Exception:
    pass


# ==================== KONFIGURASI ====================
class Config:
    MODEL_NAME     = "indolem/indobert-base-uncased"
    MAX_LENGTH     = 128

    INTENT_CLASSES   = ['crisis', 'complaint', 'farewell',
                        'question', 'neutral_statement', 'greeting']
    EMOTION_CLASSES  = ['hopelessness', 'fear', 'anxiety', 'sadness',
                        'neutral', 'anger']
    SEVERITY_CLASSES = ['HIGH', 'MEDIUM', 'LOW']

    MICRO_BATCH_SIZE = 4
    GRAD_ACCUM_STEPS = 8        # efektif = 32
    LEARNING_RATE    = 2e-5
    NUM_EPOCHS       = 50
    WARMUP_RATIO     = 0.1
    WEIGHT_DECAY     = 0.01
    DROPOUT_RATE     = 0.1
    EARLY_STOPPING_PATIENCE = 8
    TEST_SPLIT = 0.15
    VAL_SPLIT  = 0.15
    SEED       = 42

    # Static Weights — PHQ9 diberi bobot 3x
    STATIC_WEIGHTS = {
        "phq9":     3.5,
        "intent":   1.0,
        "emotion":  1.0,
        "severity": 1.0,
    }

    SYMPTOM_NAMES = [
        "Q1 Kurang Minat", "Q2 Murung", "Q3 Gangguan Tidur",
        "Q4 Kurang Energi", "Q5 Gangguan Makan", "Q6 Rendah Diri",
        "Q7 Konsentrasi", "Q8 Psikomotor", "Q9 Ideasi Bunuh Diri",
    ]

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



    DATA_PATH      = "data/processed/unified_dataset_v2.csv"
    CHECKPOINT_DIR = "checkpoints_eks2_static_4"
    OUTPUT_DIR     = "outputs_eks2_static_4"
    LOG_DIR        = "logs_eks2_static_4"

    def __init__(self):
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)
        self.EFFECTIVE_BATCH_SIZE = self.MICRO_BATCH_SIZE * self.GRAD_ACCUM_STEPS
        self.RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")


# ==================== MODEL ====================
class IndoBERTMultiTask(nn.Module):
    """IndoBERT Multi-task tanpa SCA dan SCL."""
    def __init__(self, config):
        super().__init__()
        H = 768
        self.bert    = AutoModel.from_pretrained(config.MODEL_NAME)
        self.dropout = nn.Dropout(config.DROPOUT_RATE)

        def head(n):
            return nn.Sequential(
                nn.Linear(H, H//2), nn.ReLU(),
                nn.Dropout(config.DROPOUT_RATE),
                nn.Linear(H//2, n))

        self.phq9_head     = head(9)
        self.intent_head   = head(len(config.INTENT_CLASSES))
        self.emotion_head  = head(len(config.EMOTION_CLASSES))
        self.severity_head = head(len(config.SEVERITY_CLASSES))

    def forward(self, input_ids, attention_mask):
        o    = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pool = self.dropout(o.pooler_output)
        return (self.phq9_head(pool),
                self.intent_head(pool),
                self.emotion_head(pool),
                self.severity_head(pool))


# ==================== LOSS ====================
class MultiTaskLoss(nn.Module):
    def __init__(self, config, phq9_pos_weight=None):
        super().__init__()
        self.bce      = nn.BCEWithLogitsLoss(pos_weight=phq9_pos_weight)
        self.ce       = nn.CrossEntropyLoss()
        self.weights  = config.STATIC_WEIGHTS

    def forward(self, phq_l, int_l, emo_l, sev_l,
                phq_t, int_t, emo_t, sev_t):
        l_phq  = self.bce(phq_l, phq_t)
        l_int  = self.ce(int_l, int_t)
        l_emo  = self.ce(emo_l, emo_t)
        l_sev  = self.ce(sev_l, sev_t)
        total  = (self.weights["phq9"]     * l_phq  +
                  self.weights["intent"]   * l_int  +
                  self.weights["emotion"]  * l_emo  +
                  self.weights["severity"] * l_sev)
        return total, {"total": total.item(), "phq9": l_phq.item(),
                       "intent": l_int.item(), "emotion": l_emo.item(),
                       "severity": l_sev.item()}


# ==================== DATASET ====================
class PHQDataset(Dataset):
    def __init__(self, texts, intents, emotions, severities,
                 phq9_labels, tokenizer, config):
        self.texts      = texts
        self.intents    = intents
        self.emotions   = emotions
        self.severities = severities
        self.phq9       = phq9_labels
        self.tok        = tokenizer
        self.config     = config

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tok(
            str(self.texts[idx]), truncation=True,
            padding="max_length", max_length=self.config.MAX_LENGTH,
            return_tensors="pt")
        return {
            "input_ids":      enc["input_ids"].flatten(),
            "attention_mask": enc["attention_mask"].flatten(),
            "intent_label":   torch.tensor(self.intents[idx],    dtype=torch.long),
            "emotion_label":  torch.tensor(self.emotions[idx],   dtype=torch.long),
            "severity_label": torch.tensor(self.severities[idx], dtype=torch.long),
            "phq9_labels":    torch.tensor(self.phq9[idx],       dtype=torch.float),
        }


# ==================== DATA ====================
def load_data(config):
    df = pd.read_csv(config.DATA_PATH)
    for col, d in [("text",""),("intent","neutral_statement"),
                   ("emotion","neutral"),("severity","LOW"),("phq9","NONE")]:
        df[col] = df[col].fillna(d)
    print(f"Total sampel: {len(df)}")

    enc = {}
    for col, cls in [("intent",   config.INTENT_CLASSES),
                     ("emotion",  config.EMOTION_CLASSES),
                     ("severity", config.SEVERITY_CLASSES)]:
        le = LabelEncoder().fit(cls)
        v  = df[col].isin(cls)
        e  = np.zeros(len(df), dtype=int)
        e[v] = le.transform(df[col][v])
        enc[col] = e

    phq9 = np.zeros((len(df), 9))
    for i, val in enumerate(df["phq9"].values):
        if pd.notna(val) and val != "NONE":
            for ind in str(val).replace(" ","").split(","):
                if ind.startswith("Q") and len(ind)==2:
                    try:
                        idx = int(ind[1])-1
                        if 0<=idx<9: phq9[i,idx]=1
                    except: pass

    # Hitung pos_weight
    pos_counts = phq9.sum(axis=0)
    neg_counts = len(phq9) - pos_counts
    pos_weight = neg_counts / (pos_counts + 1e-6)

    X, ys = df["text"].values, df["severity"].values
    Xt,Xte,it,ite,et,ete,st,ste,pt,pte = train_test_split(
        X, enc["intent"], enc["emotion"], enc["severity"], phq9,
        test_size=config.TEST_SPLIT, random_state=config.SEED, stratify=ys)
    vs = config.VAL_SPLIT / (1 - config.TEST_SPLIT)
    Xtr,Xvl,itr,ivl,etr,evl,str_,svl,ptr,pvl = train_test_split(
        Xt,it,et,st,pt, test_size=vs,
        random_state=config.SEED, stratify=st)

    print(f"Train={len(Xtr)} | Val={len(Xvl)} | Test={len(Xte)}")
    return (Xtr,itr,etr,str_,ptr),(Xvl,ivl,evl,svl,pvl),(Xte,ite,ete,ste,pte), pos_weight


# ==================== EARLY STOPPING ====================
class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.counter  = 0
        self.best     = None

    def step(self, score):
        if self.best is None or score > self.best:
            self.best = score; self.counter = 0
            print(f"   ES: naik +{score-( self.best or 0):.4f} -> {score:.4f}")
            return False
        self.counter += 1
        print(f"   ES: tidak ada peningkatan ({self.counter}/{self.patience})")
        if self.counter >= self.patience:
            print(f"   ES: berhenti. Best={self.best:.4f}")
            return True
        return False


# ==================== TRAIN EPOCH ====================
def train_epoch(model, loader, optimizer, scheduler, criterion, config):
    model.train()
    totals = {"total":0,"phq9":0,"intent":0,"emotion":0,"severity":0}
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="Training")):
        ids   = batch["input_ids"].to(config.DEVICE)
        mask  = batch["attention_mask"].to(config.DEVICE)
        phq_t = batch["phq9_labels"].to(config.DEVICE)
        int_t = batch["intent_label"].to(config.DEVICE)
        emo_t = batch["emotion_label"].to(config.DEVICE)
        sev_t = batch["severity_label"].to(config.DEVICE)

        pl, il, el, sl = model(ids, mask)
        loss, parts    = criterion(pl, il, el, sl, phq_t, int_t, emo_t, sev_t)
        (loss / config.GRAD_ACCUM_STEPS).backward()

        for k, v in parts.items(): totals[k] += v

        if (step+1) % config.GRAD_ACCUM_STEPS == 0:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()

    n = len(loader)
    return {k: round(v/n, 4) for k, v in totals.items()}


# ==================== EVALUATE ====================
def evaluate(model, loader, criterion, config):
    model.eval()
    ap = {k:[] for k in ["intent","emotion","severity","phq9"]}
    al = {k:[] for k in ["intent","emotion","severity","phq9"]}
    total_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            ids   = batch["input_ids"].to(config.DEVICE)
            mask  = batch["attention_mask"].to(config.DEVICE)
            phq_t = batch["phq9_labels"].to(config.DEVICE)
            int_t = batch["intent_label"].to(config.DEVICE)
            emo_t = batch["emotion_label"].to(config.DEVICE)
            sev_t = batch["severity_label"].to(config.DEVICE)

            pl, il, el, sl = model(ids, mask)
            loss, _        = criterion(pl, il, el, sl, phq_t, int_t, emo_t, sev_t)
            total_loss    += loss.item()

            ap["intent"].extend(torch.argmax(il,1).cpu().numpy())
            ap["emotion"].extend(torch.argmax(el,1).cpu().numpy())
            ap["severity"].extend(torch.argmax(sl,1).cpu().numpy())
            ap["phq9"].extend((torch.sigmoid(pl)>0.5).cpu().numpy())
            al["intent"].extend(int_t.cpu().numpy())
            al["emotion"].extend(emo_t.cpu().numpy())
            al["severity"].extend(sev_t.cpu().numpy())
            al["phq9"].extend(phq_t.cpu().numpy())

    metrics = {}
    for task in ["intent","emotion","severity"]:
        metrics[task] = {
            "accuracy":  round(accuracy_score(al[task], ap[task]), 4),
            "f1_macro":  round(f1_score(al[task], ap[task],
                                        average="macro", zero_division=0), 4),
            "f1_weighted": round(f1_score(al[task], ap[task],
                                          average="weighted", zero_division=0), 4),
        }

    labels = np.array(al["phq9"]); preds = np.array(ap["phq9"])
    jac = []
    for i in range(len(preds)):
        p = preds[i].astype(bool); t = labels[i].astype(bool)
        u = np.logical_or(p,t).sum()
        jac.append(np.logical_and(p,t).sum()/u if u>0 else 1.0)

    metrics["phq9"] = {
        "macro_f1":    round(f1_score(labels, preds, average="macro",    zero_division=0), 4),
        "micro_f1":    round(f1_score(labels, preds, average="micro",    zero_division=0), 4),
        "weighted_f1": round(f1_score(labels, preds, average="weighted", zero_division=0), 4),
        "jaccard":     round(float(np.mean(jac)), 4),
        "hamming_loss":round(float(np.mean(preds != labels)), 4),
        "per_indicator": {}
    }
    for i, name in enumerate(config.SYMPTOM_NAMES):
        metrics["phq9"]["per_indicator"][name] = {
            "f1":        round(f1_score(labels[:,i], preds[:,i], zero_division=0), 4),
            "precision": round(precision_score(labels[:,i], preds[:,i], zero_division=0), 4),
            "recall":    round(recall_score(labels[:,i], preds[:,i], zero_division=0), 4),
            "support":   int(labels[:,i].sum()),
        }

    return round(total_loss/len(loader), 4), metrics


# ==================== LOGGER ====================
class TrainingLogger:
    def __init__(self, config):
        self.run_id   = config.RUN_ID
        self.log_dir  = config.LOG_DIR
        self.history  = []
        self.csv_path = os.path.join(self.log_dir, f"Eks2_Static_{config.RUN_ID}.csv")
        self.txt_path = os.path.join(self.log_dir, f"Eks2_Static_{config.RUN_ID}.txt")
        self.json_path= os.path.join(self.log_dir, f"Eks2_Static_{config.RUN_ID}.json")

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "Epoch","Train Total","Train PHQ9","Train Intent",
                "Train Emotion","Train Severity",
                "Val Loss","Val PHQ9 F1","Val Intent F1",
                "Val Emotion F1","Val Severity F1","Best?",
            ])
        with open(self.txt_path, "w", encoding="utf-8") as f:
            f.write("="*70+"\n")
            f.write("TRAINING LOG -- Eks2 Static Weight: IndoBERT Multi-task\n")
            f.write(f"Run ID  : {config.RUN_ID}\n")
            f.write(f"Weights : {config.STATIC_WEIGHTS}\n")
            f.write("="*70+"\n\n")
        print(f"Log disimpan: {self.log_dir}/")

    def log_epoch(self, epoch, train_losses, val_loss, val_metrics, is_best):
        r = {
            "epoch": epoch,
            "train_total":    round(train_losses["total"],    4),
            "train_phq9":     round(train_losses["phq9"],     4),
            "train_intent":   round(train_losses["intent"],   4),
            "train_emotion":  round(train_losses["emotion"],  4),
            "train_severity": round(train_losses["severity"], 4),
            "val_loss":         round(val_loss, 4),
            "val_phq9_f1":      val_metrics["phq9"]["macro_f1"],
            "val_intent_f1":    val_metrics["intent"]["f1_macro"],
            "val_emotion_f1":   val_metrics["emotion"]["f1_macro"],
            "val_severity_f1":  val_metrics["severity"]["f1_macro"],
        }
        self.history.append(r)

        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump({"experiment":"Eks2_Static","history":self.history}, f, indent=2)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, r["train_total"], r["train_phq9"], r["train_intent"],
                r["train_emotion"], r["train_severity"],
                r["val_loss"], r["val_phq9_f1"], r["val_intent_f1"],
                r["val_emotion_f1"], r["val_severity_f1"],
                "BEST" if is_best else "",
            ])
        with open(self.txt_path, "a", encoding="utf-8") as f:
            bm = " <- BEST" if is_best else ""
            f.write(f"Ep{epoch:>3} | PHQ9={r['val_phq9_f1']:.4f} "
                    f"Int={r['val_intent_f1']:.4f} "
                    f"Emo={r['val_emotion_f1']:.4f} "
                    f"Sev={r['val_severity_f1']:.4f}{bm}\n")

    def finalize(self, test_metrics, actual_ep, best_val):
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write("\n"+"="*70+"\n")
            f.write(f"SELESAI: {actual_ep} epoch | Best val PHQ-9: {best_val:.4f}\n")
            f.write(f"Test PHQ-9 Macro-F1: {test_metrics['phq9']['macro_f1']:.4f}\n")
            f.write("="*70+"\n")


# ==================== MAIN ====================
def main():
    config = Config()
    torch.manual_seed(config.SEED); np.random.seed(config.SEED)

    print("\n"+"="*65)
    print("  Eks2 Static Weight — IndoBERT Multi-task")
    print(f"  Weights: {config.STATIC_WEIGHTS}")
    print(f"  Device : {config.DEVICE}")
    print("="*65)

    logger = TrainingLogger(config)
    (Xtr,itr,etr,str_,ptr),(Xvl,ivl,evl,svl,pvl),(Xte,ite,ete,ste,pte), pos_weight = load_data(config)

    print("\nMemuat tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    tr_ds = PHQDataset(Xtr,itr,etr,str_,ptr, tokenizer, config)
    vl_ds = PHQDataset(Xvl,ivl,evl,svl,pvl, tokenizer, config)
    ts_ds = PHQDataset(Xte,ite,ete,ste,pte, tokenizer, config)
    tr_ld = DataLoader(tr_ds, batch_size=config.MICRO_BATCH_SIZE, shuffle=True,  num_workers=2)
    vl_ld = DataLoader(vl_ds, batch_size=config.MICRO_BATCH_SIZE, shuffle=False, num_workers=2)
    ts_ld = DataLoader(ts_ds, batch_size=config.MICRO_BATCH_SIZE, shuffle=False, num_workers=2)

    print("\nBuilding IndoBERT Multi-task (Static Weight)...")
    model = IndoBERTMultiTask(config).to(config.DEVICE)
    print(f"  Total params: {sum(p.numel() for p in model.parameters()):,}")

    pos_w     = torch.tensor(pos_weight, device=config.DEVICE)
    criterion = MultiTaskLoss(config, phq9_pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=config.LEARNING_RATE,
                                   weight_decay=config.WEIGHT_DECAY)
    upd       = len(tr_ld) // config.GRAD_ACCUM_STEPS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(upd * config.NUM_EPOCHS * config.WARMUP_RATIO),
        upd * config.NUM_EPOCHS)
    es = EarlyStopping(config.EARLY_STOPPING_PATIENCE)

    print(f"\nStarting training (max {config.NUM_EPOCHS} epoch, ES={config.EARLY_STOPPING_PATIENCE})...")
    best_val_f1, actual_ep = 0.0, 0

    for epoch in range(config.NUM_EPOCHS):
        print(f"\n{'='*60}\nEpoch {epoch+1}/{config.NUM_EPOCHS}\n{'='*60}")
        tr_info = train_epoch(model, tr_ld, optimizer, scheduler, criterion, config)
        print(f"Train: total={tr_info['total']:.4f} phq9={tr_info['phq9']:.4f} "
              f"intent={tr_info['intent']:.4f} emo={tr_info['emotion']:.4f} "
              f"sev={tr_info['severity']:.4f}")

        val_loss, val_met = evaluate(model, vl_ld, criterion, config)
        print(f"Val Loss    : {val_loss:.4f}")
        print(f"Val PHQ-9 F1: {val_met['phq9']['macro_f1']:.4f}  "
              f"Intent: {val_met['intent']['f1_macro']:.4f}  "
              f"Emo: {val_met['emotion']['f1_macro']:.4f}  "
              f"Sev: {val_met['severity']['f1_macro']:.4f}")

        actual_ep = epoch + 1
        is_best   = val_met["phq9"]["macro_f1"] > best_val_f1
        if is_best:
            best_val_f1 = val_met["phq9"]["macro_f1"]
            torch.save({
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "val_phq9_f1":      best_val_f1,
            }, os.path.join(config.CHECKPOINT_DIR, "best_eks2_static4.pt"))
            print(f"Saved best model -- Val PHQ-9 F1: {best_val_f1:.4f}")

        logger.log_epoch(epoch+1, tr_info, val_loss, val_met, is_best)
        if es.step(val_met["phq9"]["macro_f1"]): break

    # Test evaluation
    print(f"\n{'='*60}\nFinal Test Evaluation -- {actual_ep} epoch\n{'='*60}")
    ckpt = torch.load(os.path.join(config.CHECKPOINT_DIR, "best_eks2_static4.pt"),
                      map_location=config.DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    _, test_met = evaluate(model, ts_ld, criterion, config)

    print(f"\n{'='*60}\nHASIL TEST -- Eks2 Static: IndoBERT Multi-task\n{'='*60}")
    phq = test_met["phq9"]
    print(f"PHQ-9 Macro-F1    : {phq['macro_f1']:.4f}")
    print(f"PHQ-9 Micro-F1    : {phq['micro_f1']:.4f}")
    print(f"PHQ-9 Jaccard     : {phq['jaccard']:.4f}")
    print(f"PHQ-9 Hamming Loss: {phq['hamming_loss']:.4f}")
    print(f"\n  {'Indikator':<30} {'F1':>7} {'Precision':>10} {'Recall':>8} {'Support':>8}")
    print(f"  {'-'*65}")
    for name, v in phq["per_indicator"].items():
        print(f"  {name:<30} {v['f1']:>7.4f} {v['precision']:>10.4f} "
              f"{v['recall']:>8.4f} {v['support']:>8}")
    for task in ["intent","emotion","severity"]:
        m = test_met[task]
        print(f"\n{task.capitalize()}: Accuracy={m['accuracy']:.4f} | Macro-F1={m['f1_macro']:.4f}")

    logger.finalize(test_met, actual_ep, best_val_f1)

    out = {
        "experiment":    "Eks2_Static_IndoBERT_Multi",
        "static_weights": config.STATIC_WEIGHTS,
        "run_id":        config.RUN_ID,
        "best_val_f1":   float(best_val_f1),
        "actual_epochs": actual_ep,
        "test_metrics":  test_met,
    }
    out_path = os.path.join(config.OUTPUT_DIR, f"results_eks2_static_{config.RUN_ID}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nHasil disimpan: {out_path}")


if __name__ == "__main__":
    main()