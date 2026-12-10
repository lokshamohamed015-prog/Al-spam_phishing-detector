import re, sys, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

URL = re.compile(r"https?://\S+|www\.\S+")
BAD_TLD = (".top", ".xyz", ".click", ".site", "bit.ly")
URGENT = ["عاجل", "فورا", "حالا", "اخر فرصة", "الفرصة الاخيرة", "urgent", "immediately", "خلال 24"]
SENSITIVE = ["otp", "رقم سري", "الرقم السري", "رقم قومي", "الرقم القومي", "بطاقة", "password", "كود"]

def normalize(t):
    t = t.lower()
    t = re.sub(r"[\u064B-\u0652]", "", t)          # حذف التشكيل
    t = re.sub(r"[إأآ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    return t

def extra_features(texts):
    rows = []
    for t in texts:
        n = normalize(t); urls = URL.findall(t)
        rows.append([len(urls) > 0,
                     any(u.lower().endswith(BAD_TLD) or any(b in u.lower() for b in BAD_TLD) for u in urls),
                     any(normalize(w) in n for w in URGENT),
                     any(normalize(w) in n for w in SENSITIVE),
                     len(re.findall(r"\d", t)) / max(len(t), 1)])
    return np.array(rows, dtype=float)

def keyword_rule(texts):   # baseline: قواعد ثابتة
    kws = ["جايزة", "مبروك", "اربح", "ايقاف"]
    return np.array([int(any(k in normalize(t) for k in kws)) for t in texts])

def build(vec, texts, fit=False):
    X = [normalize(t) for t in texts]
    W = vec.fit_transform(X) if fit else vec.transform(X)
    return hstack([W, csr_matrix(extra_features(texts))]).tocsr()

if __name__ == "__main__":
    df = pd.read_csv("data/messages.csv").dropna()
    y = (df.label == "spam").astype(int).values
    Xtr_t, Xte_t, ytr, yte = train_test_split(np.array(df.text.astype(str).tolist(), dtype=object), y, test_size=0.3, stratify=y, random_state=42)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    Xtr, Xte = build(vec, Xtr_t, True), build(vec, Xte_t)
    models = {"Keyword rules (baseline)": None, "Naive Bayes": MultinomialNB(),
              "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
              "Linear SVM": LinearSVC(class_weight="balanced")}
    res, preds = [], {}
    for name, m in models.items():
        if m is None: p = keyword_rule(Xte_t)
        else: m.fit(Xtr, ytr); p = m.predict(Xte)
        preds[name] = p
        res.append([name, precision_score(yte, p), recall_score(yte, p), f1_score(yte, p)])
    out = pd.DataFrame(res, columns=["Model", "Precision", "Recall", "F1"]).round(3)
    print(out.to_string(index=False)); out.to_csv("results.csv", index=False)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, (n, p) in zip(ax, preds.items()):
        ConfusionMatrixDisplay(confusion_matrix(yte, p), display_labels=["ham", "spam"]).plot(ax=a, colorbar=False)
        a.set_title(n, fontsize=9)
    plt.tight_layout(); plt.savefig("confusion_matrices.png", dpi=150)
    best = models["Logistic Regression"]       # اخترناه عشان نقدر نفسر القرار
    joblib.dump((vec, best), "model.joblib"); print("saved model.joblib")
