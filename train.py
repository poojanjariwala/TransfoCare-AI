# OWNER: Dhruv
# Data cleaning, model training, accuracy report
# Rehearsal build made with AI help (Claude). Write fresh code at the finale.

import json, os, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from dga import *

os.chdir(os.path.dirname(os.path.abspath(__file__)))

CN = {"局部放电": "PD", "低能放电": "D1", "高能放电": "D2", "低温过热": "T1/T2", "中温过热": "T1/T2", "高温过热": "T3"}
train = pd.read_excel("data/data.xlsx")
train["fault"] = train["故障类型"].map(CN)          # normal rows become NaN
train = train.dropna(subset=["fault"])
tc = pd.read_excel("data/tc10.xlsx")
tc["fault"] = tc["fault"].map(dict(enumerate(CLASSES)))

key = lambda d: d[GASES].astype(float).round(0).apply(tuple, axis=1)
before = len(train)
train = train[~key(train).isin(set(key(tc)))]       # no benchmark leakage
leaked = before - len(train)
train = train.loc[~key(train).duplicated()]         # no duplicates across splits
y = train["fault"].map(CLASSES.index)
Xtr, Xte, ytr, yte = train_test_split(features(train), y, test_size=0.2, stratify=y, random_state=42)

models = {"XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=42),
          "RandomForest": RandomForestClassifier(n_estimators=400, random_state=42)}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
report = {"train_rows": len(Xtr), "test_rows": len(Xte), "tc10_rows": len(tc), "leaked_rows_removed": leaked}
for n, m in models.items():
    s = cross_val_score(m, Xtr, ytr, cv=cv)
    m.fit(Xtr, ytr)
    p, q = m.predict(Xte), m.predict(features(tc))
    yt = tc["fault"].map(CLASSES.index)
    report[n] = {"cv": round(s.mean(), 3), "test": round(accuracy_score(yte, p), 3),
                 "test_f1": round(f1_score(yte, p, average="macro"), 3),
                 "tc10": round(accuracy_score(yt, q), 3), "tc10_f1": round(f1_score(yt, q, average="macro"), 3),
                 "tc10_confusion": confusion_matrix(yt, q).tolist()}
for n, f in [("Duval", duval), ("IEC_ratio", iec_ratio)]:
    for label, d in [("test", train.loc[Xte.index]), ("tc10", tc)]:
        p = d[GASES].apply(f, axis=1)
        report.setdefault(n, {})[label] = round(float((p == d["fault"]).mean()), 3)
        report[n][label + "_undetermined"] = int(p.isin(["ND", "DT"]).sum())
for label, d, X in [("test", train.loc[Xte.index], Xte), ("tc10", tc, features(tc))]:
    ai = np.array(CLASSES)[models["XGBoost"].predict(X)]
    agree = ai == d[GASES].apply(duval, axis=1).to_numpy()
    report.setdefault("trust_gate", {})[label] = {"cases": len(d), "agree": int(agree.sum()),
        "correct_when_agree": int((ai[agree] == d["fault"].to_numpy()[agree]).sum())}
joblib.dump(models["XGBoost"], "model.joblib")
json.dump(report, open("metrics.json", "w"), indent=1)
print(json.dumps(report))
