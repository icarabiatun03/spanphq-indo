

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
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import json, os, csv, warnings
from datetime import datetime
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.set_verbosity_error()

import os as _os
_os.environ["TRANSFORMERS_OFFLINE"] = "1"
_os.environ["HF_DATASETS_OFFLINE"]  = "1"
try:
    import transformers.safetensors_conversion as _sc
    _sc.auto_conversion = lambda *a, **kw: None
except Exception:
    pass


# ==================== KONFIGURASI ====================
class Config:
    MODEL_NAME     = "indolem/indobert-base-uncased"
    MAX_LENGTH     = 128
    PHQ_MAX_LENGTH = 64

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

    SCA_NUM_HEADS     = 4
    SCA_NUM_BLOCKS    = 2
    TEMPERATURE_SCL   = 0.07
    JACCARD_THRESHOLD = 0.3
    ALPHA             = 0.3

    # ----- Static Weights — tidak berubah sepanjang training -----
    STATIC_WEIGHTS = {
        "phq9":     3.5,
        "intent":   1.0,
        "emotion":  1.0,
        "severity": 1.0,
    }

    TASK_ORDER = ['phq9', 'intent', 'emotion', 'severity']

    PHQ_DESCRIPTIONS = [
        "Kurang tertarik atau kurang suka dalam melakukan apapun",
        "Merasa murung, pilu, atau putus asa",
        "Sulit untuk tidur atau bertahan tidur, atau terlalu banyak tidur",
        "Merasa lelah atau kurang bertenaga",
        "Kurang nafsu makan atau makan terlalu banyak",
        "Merasa buruk akan diri sendiri atau merasa bahwa anda adalah orang yang gagal atau telah mengecewakan diri sendiri atau keluarga anda",
        "Sulit berkonsentrasi pada sesuatu, misalnya membaca koran atau menonton televisi",
        "Bergerak atau berbicara sangat lambat sehingga orang lain memperhatikannya, atau sebaliknya sedemikian resah dan gelisah sehingga anda bergerak jauh lebih banyak dari biasanya",
        "Memikirkan bahwa anda lebih baik mati atau melukai diri anda sendiri dengan sesuatu cara",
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
    CHECKPOINT_DIR = "checkpoints_eks4_static"
    OUTPUT_DIR     = "outputs_eks4_static"
    LOG_DIR        = "logs_eks4_static"

    def __init__(self):
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)
        self.EFFECTIVE_BATCH_SIZE = self.MICRO_BATCH_SIZE * self.GRAD_ACCUM_STEPS
        self.RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.N_TASKS = len(self.TASK_ORDER)


# ==================== STATIC WEIGHTING ====================
# Tidak ada class tambahan — bobot diambil langsung dari Config.STATIC_WEIGHTS
# dan diterapkan sekali di SpanPHQMTLoss tanpa perubahan sepanjang training.

    def update(self, epoch_losses: dict):
        """
        Panggil di akhir setiap epoch dengan rata-rata loss per tugas.
        epoch_losses: {'phq9': float, 'intent': float, ...}
        """
        self.loss_history.append(
            {t: epoch_losses[t] for t in self.task_order}
        )


# ==================== TRAINING LOGGER ====================
class TrainingLogger:
    def __init__(self, config):
        self.run_id  = config.RUN_ID
        self.log_dir = config.LOG_DIR
        self.history = []
        self.json_path = os.path.join(self.log_dir,
            f"Eks4_Static_{self.run_id}.json")
        self.csv_path  = os.path.join(self.log_dir,
            f"Eks4_Static_{self.run_id}.csv")
        self.txt_path  = os.path.join(self.log_dir,
            f"Eks4_Static_{self.run_id}.txt")

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "Epoch","Train Total","Train PHQ9","Train Intent",
                "Train Emotion","Train Severity",
                "Val Loss","Val PHQ9 F1","Val Intent F1",
                "Val Emotion F1","Val Severity F1","Best?",
            ])

        with open(self.txt_path, "w", encoding="utf-8") as f:
            f.write("="*80+"\n")
            f.write("TRAINING LOG -- Eks4 Static Weight: SpanPHQ-Indo Multi-task\n")
            f.write(f"Run ID       : {self.run_id}\n")
            f.write(f"Timestamp    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Encoder      : {config.MODEL_NAME}\n")
            f.write(f"Batch        : micro={config.MICRO_BATCH_SIZE}, "
                    f"accum={config.GRAD_ACCUM_STEPS}, "
                    f"efektif={config.EFFECTIVE_BATCH_SIZE}\n")
            f.write(f"Metode weight: Static Equal Weighting (1.0 per tugas)\n")
            f.write("="*80+"\n\n")

        print(f"Log Static disimpan: {self.log_dir}/")

    def log_epoch(self, epoch, train_losses, val_loss, val_metrics, is_best):
        r = {
            "epoch":           epoch,
            "train_total":     round(train_losses["total"],    4),
            "train_phq9":      round(train_losses["phq9"],     4),
            "train_intent":    round(train_losses["intent"],   4),
            "train_emotion":   round(train_losses["emotion"],  4),
            "train_severity":  round(train_losses["severity"], 4),
            "val_loss":        round(val_loss, 4),
            "val_phq9_f1":     round(val_metrics["phq9"]["macro_f1"],     4),
            "val_intent_f1":   round(val_metrics["intent"]["f1_macro"],   4),
            "val_emotion_f1":  round(val_metrics["emotion"]["f1_macro"],  4),
            "val_severity_f1": round(val_metrics["severity"]["f1_macro"], 4),
            "is_best":         is_best,
        }
        self.history.append(r)

        with open(self.json_path,"w",encoding="utf-8") as f:
            json.dump({"experiment":"Eks4_Static","run_id":self.run_id,
                       "history":self.history},f,indent=2)

        with open(self.csv_path,"a",newline="",encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch,r["train_total"],r["train_phq9"],r["train_intent"],
                r["train_emotion"],r["train_severity"],
                r["val_loss"],r["val_phq9_f1"],r["val_intent_f1"],
                r["val_emotion_f1"],r["val_severity_f1"],
                "BEST" if is_best else "",
            ])

        with open(self.txt_path,"a",encoding="utf-8") as f:
            if epoch==1:
                f.write(
                    f"{'Ep':>4} | {'PHQ9F1':>7} | "
                    f"{'IntF1':>7} {'EmoF1':>7} {'SevF1':>7} | "
                    f"{'ValLoss':>8} | Best\n"
                )
                f.write("-"*65+"\n")
            bm = " <- BEST" if is_best else ""
            f.write(
                f"{epoch:>4} | {r['val_phq9_f1']:>7.4f} | "
                f"{r['val_intent_f1']:>7.4f} {r['val_emotion_f1']:>7.4f} "
                f"{r['val_severity_f1']:>7.4f} | "
                f"{r['val_loss']:>8.4f} |{bm}\n"
            )

    def finalize(self, test_metrics, actual_epochs, best_val_f1):
        with open(self.txt_path,"a",encoding="utf-8") as f:
            f.write("\n"+"="*80+"\nHASIL TEST AKHIR\n")
            f.write(f"  Epoch: {actual_epochs} | Best Val F1: {best_val_f1:.4f}\n\n")
            for k in ["macro_f1","micro_f1","weighted_f1","jaccard","hamming_loss"]:
                f.write(f"  PHQ9 {k:<20} {test_metrics['phq9'][k]:>10.4f}\n")
            f.write("  Per-Indikator:\n")
            for name,v in test_metrics["phq9"]["per_indicator"].items():
                f.write(f"    {name}: F1={v['f1']:.4f} "
                        f"P={v['precision']:.4f} R={v['recall']:.4f} "
                        f"N={v['support']}\n")
            for task in ["intent","emotion","severity"]:
                m=test_metrics[task]
                f.write(f"  {task.upper()}: "
                        f"acc={m['accuracy']:.4f} f1={m['f1_macro']:.4f}\n")
            f.write("="*80+"\n")
        print(f"Log final: {self.txt_path}")


# ==================== METRIK ====================
def compute_phq9_metrics(all_labels, all_preds, symptom_names):
    """Metrik 2D (N,9) -- setara Zhang et al. 2023."""
    metrics = {
        "macro_f1":    f1_score(all_labels, all_preds, average="macro",    zero_division=0),
        "micro_f1":    f1_score(all_labels, all_preds, average="micro",    zero_division=0),
        "weighted_f1": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        "accuracy":    accuracy_score(all_labels.flatten(), all_preds.flatten()),
    }
    jac = []
    for i in range(len(all_preds)):
        p=all_preds[i].astype(bool); t=all_labels[i].astype(bool)
        u=np.logical_or(p,t).sum()
        jac.append(np.logical_and(p,t).sum()/u if u>0 else 1.0)
    metrics["jaccard"]      = float(np.mean(jac))
    metrics["hamming_loss"] = float(np.mean(all_preds != all_labels))
    metrics["per_indicator"] = {}
    for i, name in enumerate(symptom_names):
        metrics["per_indicator"][name] = {
            "f1":        round(f1_score(all_labels[:,i],all_preds[:,i],zero_division=0),4),
            "precision": round(precision_score(all_labels[:,i],all_preds[:,i],zero_division=0),4),
            "recall":    round(recall_score(all_labels[:,i],all_preds[:,i],zero_division=0),4),
            "support":   int(all_labels[:,i].sum()),
        }
    return metrics


# ==================== EARLY STOPPING ====================
class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4):
        self.patience,self.min_delta=patience,min_delta
        self.counter,self.best_score,self.should_stop=0,None,False

    def step(self, val_f1):
        if self.best_score is None:
            self.best_score=val_f1; print(f"   ES: skor awal = {val_f1:.4f}")
        elif val_f1>self.best_score+self.min_delta:
            print(f"   ES: naik +{val_f1-self.best_score:.4f} -> {val_f1:.4f}")
            self.best_score,self.counter=val_f1,0
        else:
            self.counter+=1
            print(f"   ES: tidak ada peningkatan ({self.counter}/{self.patience})")
            if self.counter>=self.patience:
                self.should_stop=True
                print(f"   ES: berhenti. Best={self.best_score:.4f}")
        return self.should_stop


# ==================== DATASET ====================
class SpanPHQMTDataset(Dataset):
    def __init__(self,texts,intents,emotions,severities,phq9_labels,tokenizer,config):
        self.texts=texts;self.intents=intents;self.emotions=emotions
        self.severities=severities;self.phq9_labels=phq9_labels
        self.tokenizer=tokenizer;self.config=config
        phq_enc=tokenizer(config.PHQ_DESCRIPTIONS,truncation=True,
                          padding="max_length",max_length=config.PHQ_MAX_LENGTH,
                          return_tensors="pt")
        self.phq_input_ids=phq_enc["input_ids"]
        self.phq_attention_mask=phq_enc["attention_mask"]

    def __len__(self): return len(self.texts)

    def __getitem__(self,idx):
        enc=self.tokenizer(str(self.texts[idx]),truncation=True,
                           padding="max_length",max_length=self.config.MAX_LENGTH,
                           return_tensors="pt")
        return {
            "post_input_ids":      enc["input_ids"].flatten(),
            "post_attention_mask": enc["attention_mask"].flatten(),
            "phq_input_ids":       self.phq_input_ids,
            "phq_attention_mask":  self.phq_attention_mask,
            "intent_label":   torch.tensor(self.intents[idx],    dtype=torch.long),
            "emotion_label":  torch.tensor(self.emotions[idx],   dtype=torch.long),
            "severity_label": torch.tensor(self.severities[idx], dtype=torch.long),
            "phq9_labels":    torch.tensor(self.phq9_labels[idx],dtype=torch.float),
        }


# ==================== MODEL ====================
class SCA(nn.Module):
    def __init__(self,H,heads,dr=0.1):
        super().__init__()
        self.sa=nn.MultiheadAttention(H,heads,dropout=dr,batch_first=True)
        self.n1=nn.LayerNorm(H)
        self.f1=nn.Sequential(nn.Linear(H,H*4),nn.ReLU(),nn.Dropout(dr),nn.Linear(H*4,H))
        self.n2=nn.LayerNorm(H)
        self.ca=nn.MultiheadAttention(H,heads,dropout=dr,batch_first=True)
        self.n3=nn.LayerNorm(H)
        self.f2=nn.Sequential(nn.Linear(H,H*4),nn.ReLU(),nn.Dropout(dr),nn.Linear(H*4,H))
        self.n4=nn.LayerNorm(H)

    def forward(self,X,Y):
        Xs,_=self.sa(X,X,X); Xt=self.n1(X+Xs); Xt=self.n2(Xt+self.f1(Xt))
        Zc,_=self.ca(Xt,Y,Y); Z=self.n3(Xt+Zc); return self.n4(Z+self.f2(Z))


class SpanPHQIndoMT(nn.Module):
    def __init__(self,config):
        super().__init__(); H=768
        self.bert=AutoModel.from_pretrained(config.MODEL_NAME)
        self.dropout=nn.Dropout(config.DROPOUT_RATE)
        self.ctx_sca=nn.ModuleList([SCA(H,config.SCA_NUM_HEADS,config.DROPOUT_RATE)
                                    for _ in range(config.SCA_NUM_BLOCKS)])
        self.sym_ffn=nn.Sequential(nn.Linear(H,H//2),nn.Tanh(),
                                   nn.Dropout(config.DROPOUT_RATE),nn.Linear(H//2,1))
        self.phq_sca=nn.ModuleList([SCA(H,config.SCA_NUM_HEADS,config.DROPOUT_RATE)
                                    for _ in range(config.SCA_NUM_BLOCKS)])
        self.proj=nn.Sequential(nn.Linear(H,H),nn.ReLU(),
                                nn.Dropout(config.DROPOUT_RATE),nn.Linear(H,H))
        def head(n): return nn.Sequential(
            nn.Linear(H,H//2),nn.ReLU(),nn.Dropout(config.DROPOUT_RATE),nn.Linear(H//2,n))
        self.i_head=head(len(config.INTENT_CLASSES))
        self.e_head=head(len(config.EMOTION_CLASSES))
        self.s_head=head(len(config.SEVERITY_CLASSES))

    def _enc(self,ids,mask):
        o=self.bert(input_ids=ids,attention_mask=mask)
        return o.last_hidden_state,o.pooler_output

    def forward(self,post_ids,post_mask,phq_ids,phq_mask):
        B=post_ids.size(0)
        Hx,pool=self._enc(post_ids,post_mask)
        Hx=self.dropout(Hx); pool=self.dropout(pool)
        _,qp=self._enc(phq_ids.view(B*9,-1),phq_mask.view(B*9,-1))
        Sq=self.dropout(qp.view(B,9,768))
        Z=Sq
        for s in self.ctx_sca: Z=s(Z,Hx)
        phq_l=self.sym_ffn(Z).squeeze(-1)
        Z2=Hx
        for s in self.phq_sca: Z2=s(Z2,Sq)
        zp=self.proj(Z2[:,0,:])
        return phq_l,zp,self.i_head(pool),self.e_head(pool),self.s_head(pool)


# ==================== LOSS (menerima dynamic weights) ====================
class SCL(nn.Module):
    def __init__(self,temp=0.07,thresh=0.3):
        super().__init__(); self.temp=temp; self.thresh=thresh

    def _jac(self,l):
        inter=torch.matmul(l,l.T); rs=l.sum(dim=1,keepdim=True)
        return inter/(rs+rs.T-inter+1e-8)

    def forward(self,z,labels):
        za=torch.cat([z,z.detach()],0); la=torch.cat([labels,labels],0); N=za.size(0)
        zn=F.normalize(za,1); sm=torch.matmul(zn,zn.T)/self.temp; jm=self._jac(la)
        ms=torch.eye(N,dtype=torch.bool,device=z.device); pm=(jm>self.thresh)&~ms
        se=sm.masked_fill(ms,float("-inf")); ld=torch.logsumexp(se,1,keepdim=True)
        lp=sm-ld; loss,nv=torch.tensor(0.0,device=z.device),0
        for i in range(N):
            pi=pm[i].nonzero(as_tuple=True)[0]
            if not len(pi): continue
            loss+=-(jm[i,pi]*lp[i,pi]).sum()/len(pi); nv+=1
        return loss/max(nv,1)


class SpanPHQMTLoss(nn.Module):
    """
    Loss function yang menerima bobot dinamis dari DWA.
    Bobot diperbarui setiap epoch dari luar class ini.
    """
    def __init__(self,config,phq9_pos_weight=None):
        super().__init__(); self.config=config; self.alpha=config.ALPHA
        self.ce_i=nn.CrossEntropyLoss()
        self.ce_e=nn.CrossEntropyLoss()
        self.ce_s=nn.CrossEntropyLoss()
        self.bce=(nn.BCEWithLogitsLoss(pos_weight=phq9_pos_weight)
                  if phq9_pos_weight is not None else nn.BCEWithLogitsLoss())
        self.scl=SCL(config.TEMPERATURE_SCL, config.JACCARD_THRESHOLD)

        # Bobot awal = equal (akan diperbarui DWA setiap epoch)
        self.task_weights = {t: 1.0 for t in config.TASK_ORDER}

    def update_weights(self, new_weights: dict):
        """Dipanggil di awal setiap epoch dengan bobot baru dari DWA."""
        self.task_weights = new_weights

    def forward(self, outputs, labels):
        pl,zp,il,el,sl = outputs
        bce  = self.bce(pl, labels["phq9"])
        scl  = self.scl(zp, labels["phq9"])
        phq9 = (1 - self.alpha) * bce + self.alpha * scl

        i_l = self.ce_i(il, labels["intent"])
        e_l = self.ce_e(el, labels["emotion"])
        s_l = self.ce_s(sl, labels["severity"])

        w = self.task_weights
        total = (w["phq9"]     * phq9 +
                 w["intent"]   * i_l  +
                 w["emotion"]  * e_l  +
                 w["severity"] * s_l)

        return {"total":total, "phq9":phq9, "bce":bce, "scl":scl,
                "intent":i_l, "emotion":e_l, "severity":s_l}


# ==================== DATA PROCESSOR ====================
class DataProcessor:
    def __init__(self,config): self.config=config

    def load(self,path):
        df=pd.read_csv(path)
        for col,d in [("text",""),("intent","neutral_statement"),
                      ("emotion","neutral"),("severity","LOW"),("phq9","NONE")]:
            df[col]=df[col].fillna(d)
        print(f"Total sampel: {len(df)}")
        enc={}
        for col,cls in [("intent",self.config.INTENT_CLASSES),
                        ("emotion",self.config.EMOTION_CLASSES),
                        ("severity",self.config.SEVERITY_CLASSES)]:
            le=LabelEncoder().fit(cls); v=df[col].isin(cls)
            e=np.zeros(len(df),dtype=int); e[v]=le.transform(df[col][v]); enc[col]=e
        phq9=np.zeros((len(df),9))
        for i,val in enumerate(df["phq9"].values):
            if pd.notna(val) and val!="NONE":
                for ind in str(val).replace(" ","").split(","):
                    if ind.startswith("Q") and len(ind)==2:
                        try:
                            idx=int(ind[1])-1
                            if 0<=idx<9: phq9[i,idx]=1
                        except: pass
        X,ys=df["text"].values,df["severity"].values
        Xt,Xte,it,ite,et,ete,st,ste,pt,pte=train_test_split(
            X,enc["intent"],enc["emotion"],enc["severity"],phq9,
            test_size=self.config.TEST_SPLIT,random_state=self.config.SEED,stratify=ys)
        vs=self.config.VAL_SPLIT/(1-self.config.TEST_SPLIT)
        Xtr,Xvl,itr,ivl,etr,evl,str_,svl,ptr,pvl=train_test_split(
            Xt,it,et,st,pt,test_size=vs,random_state=self.config.SEED,stratify=st)
        print(f"Train={len(Xtr)} | Val={len(Xvl)} | Test={len(Xte)}")
        pos=ptr.sum(0); neg=len(ptr)-pos
        self.pos_weight=(neg/(pos+1e-6)).astype(np.float32)
        return ((Xtr,itr,etr,str_,ptr),(Xvl,ivl,evl,svl,pvl),(Xte,ite,ete,ste,pte))


# ==================== TRAIN / EVALUATE ====================
def train_epoch(model,loader,optimizer,scheduler,criterion,config):
    model.train()
    tl={k:0.0 for k in ["phq9","bce","scl","intent","emotion","severity"]}
    total_loss=0.0; optimizer.zero_grad()
    for step,batch in enumerate(tqdm(loader,"Training")):
        post_ids=batch["post_input_ids"].to(config.DEVICE)
        post_mask=batch["post_attention_mask"].to(config.DEVICE)
        phq_ids=batch["phq_input_ids"].to(config.DEVICE)
        phq_mask=batch["phq_attention_mask"].to(config.DEVICE)
        labels={"intent":  batch["intent_label"].to(config.DEVICE),
                "emotion":  batch["emotion_label"].to(config.DEVICE),
                "severity": batch["severity_label"].to(config.DEVICE),
                "phq9":     batch["phq9_labels"].to(config.DEVICE)}

        ld=criterion(model(post_ids,post_mask,phq_ids,phq_mask),labels)
        (ld["total"]/config.GRAD_ACCUM_STEPS).backward()
        total_loss+=ld["total"].item()
        for k in tl: tl[k]+=ld[k].item()

        if (step+1)%config.GRAD_ACCUM_STEPS==0:
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()

    rem=len(loader)%config.GRAD_ACCUM_STEPS
    if rem:
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad()

    n=len(loader); r={"total":total_loss/n}
    r.update({k:v/n for k,v in tl.items()})
    return r


def evaluate(model,loader,criterion,config):
    model.eval(); total_loss=0.0
    ap={k:[] for k in ["intent","emotion","severity","phq9"]}
    al={k:[] for k in ["intent","emotion","severity","phq9"]}

    with torch.no_grad():
        for batch in tqdm(loader,"Evaluating"):
            post_ids=batch["post_input_ids"].to(config.DEVICE)
            post_mask=batch["post_attention_mask"].to(config.DEVICE)
            phq_ids=batch["phq_input_ids"].to(config.DEVICE)
            phq_mask=batch["phq_attention_mask"].to(config.DEVICE)
            labels={"intent":  batch["intent_label"].to(config.DEVICE),
                    "emotion":  batch["emotion_label"].to(config.DEVICE),
                    "severity": batch["severity_label"].to(config.DEVICE),
                    "phq9":     batch["phq9_labels"].to(config.DEVICE)}

            outputs=model(post_ids,post_mask,phq_ids,phq_mask)
            ld=criterion(outputs,labels); total_loss+=ld["total"].item()

            pl,_,il,el,sl=outputs
            ap["intent"].extend(torch.argmax(il,1).cpu().numpy())
            ap["emotion"].extend(torch.argmax(el,1).cpu().numpy())
            ap["severity"].extend(torch.argmax(sl,1).cpu().numpy())
            ap["phq9"].extend((torch.sigmoid(pl)>0.5).cpu().numpy())
            al["intent"].extend(labels["intent"].cpu().numpy())
            al["emotion"].extend(labels["emotion"].cpu().numpy())
            al["severity"].extend(labels["severity"].cpu().numpy())
            al["phq9"].extend(labels["phq9"].cpu().numpy())

    metrics={}
    for task in ["intent","emotion","severity"]:
        metrics[task]={
            "accuracy":    accuracy_score(al[task],ap[task]),
            "f1_macro":    f1_score(al[task],ap[task],average="macro",   zero_division=0),
            "f1_weighted": f1_score(al[task],ap[task],average="weighted",zero_division=0),
        }
    metrics["phq9"]=compute_phq9_metrics(
        np.array(al["phq9"]),np.array(ap["phq9"]),config.SYMPTOM_NAMES)

    return total_loss/len(loader), metrics


# ==================== MAIN ====================
def main():
    config = Config()
    torch.manual_seed(config.SEED); np.random.seed(config.SEED)

    print("\n"+"="*65)
    print("  Eks4 Static Weight -- SpanPHQ-Indo Multi-task")
    print("  Equal static weighting (1.0 per tugas)")
    print("="*65)
    print(f"  Device        : {config.DEVICE}")
    print(f"  Run ID        : {config.RUN_ID}")
    print(f"  Efektif Batch : {config.EFFECTIVE_BATCH_SIZE}")
    print(f"  Static Weights: {config.STATIC_WEIGHTS}")

    logger    = TrainingLogger(config)
    processor = DataProcessor(config)

    (Xtr,itr,etr,str_,ptr),(Xvl,ivl,evl,svl,pvl),(Xte,ite,ete,ste,pte) = \
        processor.load(config.DATA_PATH)

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    tr_ds = SpanPHQMTDataset(Xtr,itr,etr,str_,ptr,tokenizer,config)
    vl_ds = SpanPHQMTDataset(Xvl,ivl,evl,svl,pvl,tokenizer,config)
    ts_ds = SpanPHQMTDataset(Xte,ite,ete,ste,pte,tokenizer,config)
    tr_ld = DataLoader(tr_ds,batch_size=config.MICRO_BATCH_SIZE,shuffle=True, num_workers=0)
    vl_ld = DataLoader(vl_ds,batch_size=config.MICRO_BATCH_SIZE,shuffle=False,num_workers=0)
    ts_ld = DataLoader(ts_ds,batch_size=config.MICRO_BATCH_SIZE,shuffle=False,num_workers=0)

    print("\nBuilding SpanPHQ-Indo Multi-task (Static Weight)...")
    model = SpanPHQIndoMT(config).to(config.DEVICE)
    print(f"  Total params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Static weights: PHQ9={config.STATIC_WEIGHTS['phq9']} "
          f"Intent={config.STATIC_WEIGHTS['intent']} "
          f"Emo={config.STATIC_WEIGHTS['emotion']} "
          f"Sev={config.STATIC_WEIGHTS['severity']}")

    pos_w     = torch.tensor(processor.pos_weight, device=config.DEVICE)
    criterion = SpanPHQMTLoss(config, phq9_pos_weight=pos_w)

    # Terapkan static weights sekali — tidak berubah sepanjang training
    criterion.update_weights(config.STATIC_WEIGHTS)

    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=config.LEARNING_RATE,
                                   weight_decay=config.WEIGHT_DECAY)
    upd       = len(tr_ld) // config.GRAD_ACCUM_STEPS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(upd * config.NUM_EPOCHS * config.WARMUP_RATIO),
        upd * config.NUM_EPOCHS)
    es = EarlyStopping(config.EARLY_STOPPING_PATIENCE)

    print(f"\nStarting training (max {config.NUM_EPOCHS} epochs, "
          f"ES={config.EARLY_STOPPING_PATIENCE})...")
    best_val_f1, actual_ep = 0.0, 0

    for epoch in range(config.NUM_EPOCHS):
        print(f"\n{'='*60}\nEpoch {epoch+1}/{config.NUM_EPOCHS}\n{'='*60}")

        # ── Training — bobot tidak berubah ────────────────────────────
        tr_info = train_epoch(model,tr_ld,optimizer,scheduler,criterion,config)
        print(f"Train: total={tr_info['total']:.4f} phq9={tr_info['phq9']:.4f} "
              f"intent={tr_info['intent']:.4f} emo={tr_info['emotion']:.4f} "
              f"sev={tr_info['severity']:.4f}")

        # ── Evaluasi ──────────────────────────────────────────────────
        val_loss, val_met = evaluate(model,vl_ld,criterion,config)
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
                "static_weights":   config.STATIC_WEIGHTS,
            }, os.path.join(config.CHECKPOINT_DIR, "best_eks4_static.pt"))
            print(f"Saved best model -- Val PHQ-9 F1: {best_val_f1:.4f}")

        logger.log_epoch(epoch+1, tr_info, val_loss, val_met, is_best)

        if es.step(val_met["phq9"]["macro_f1"]):
            print(f"\nEarly stopping di epoch {epoch+1}")
            break

    # ── Test Evaluation ───────────────────────────────────────────────
    print(f"\n{'='*60}\nFinal Test Evaluation -- {actual_ep} epoch\n{'='*60}")
    ckpt = torch.load(
        os.path.join(config.CHECKPOINT_DIR, "best_eks4_static.pt"),
        map_location=config.DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    _, test_met = evaluate(model, ts_ld, criterion, config)

    print(f"\n{'='*60}\nHASIL TEST -- Eks4 Static Weight: SpanPHQ Multi-task\n{'='*60}")
    print(f"PHQ-9 Macro-F1    : {test_met['phq9']['macro_f1']:.4f}")
    print(f"PHQ-9 Micro-F1    : {test_met['phq9']['micro_f1']:.4f}")
    print(f"PHQ-9 Weighted-F1 : {test_met['phq9']['weighted_f1']:.4f}")
    print(f"PHQ-9 Jaccard     : {test_met['phq9']['jaccard']:.4f}")
    print(f"PHQ-9 Hamming Loss: {test_met['phq9']['hamming_loss']:.4f}")
    print(f"\n  {'Indikator':<30} {'F1':>8} {'Precision':>10} "
          f"{'Recall':>8} {'Support':>8}")
    print(f"  {'-'*66}")
    for name,v in test_met["phq9"]["per_indicator"].items():
        print(f"  {name:<30} {v['f1']:>8.4f} {v['precision']:>10.4f} "
              f"{v['recall']:>8.4f} {v['support']:>8}")
    for task in ["intent","emotion","severity"]:
        m=test_met[task]
        print(f"\n{task.capitalize()}: Accuracy={m['accuracy']:.4f} "
              f"| Macro-F1={m['f1_macro']:.4f}")

    logger.finalize(test_met, actual_ep, best_val_f1)

    out = {
        "experiment":    "Eks4_Static_SpanPHQ_Multi",
        "method":        "Static Equal Weighting (1.0 per tugas)",
        "static_weights": config.STATIC_WEIGHTS,
        "run_id":        config.RUN_ID,
        "best_val_f1":   float(best_val_f1),
        "actual_epochs": actual_ep,
        "test_metrics":  test_met,
    }
    out_path = os.path.join(config.OUTPUT_DIR, f"results_eks4_static_{config.RUN_ID}.json")
    with open(out_path,"w",encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nHasil disimpan: {out_path}")


if __name__ == "__main__":
    main()