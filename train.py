"""
Train the phishing URL detector on a real dataset (URL dataset.csv: columns url,type).
Run:  python train.py "URL dataset.csv"
Outputs model.js (weights + test metrics) used by the website.
Features here MUST match features() in script.js.
"""
import sys, re, json, math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

NAMES = [
    "URL length", "Domain length", "Path length", "Dots in domain", "Hyphens in domain",
    "Digit ratio in URL", "Digits in domain", "Contains '@'", "Uses IP address", "Uses HTTPS",
    "Slashes in path", "Query symbols (? & =)", "Percent-encoded chars (%)",
    "Risky words (login, verify...)", "Risky domain ending (.xyz, .top...)",
    "Has port number", "Double '//' inside path", "Path has .php/.exe/.zip file",
    "Starts with www.", "No path (bare domain)", "Dots in path",
    "URL shortener domain", "Another http inside URL",
]
KEYWORDS = ["login", "signin", "verify", "secure", "update", "account", "free", "claim", "confirm",
            "kyc", "password", "lucky", "winner", "refund", "unlock", "bank", "paypal", "webscr", "ebay", "suspend"]
BAD_TLD = re.compile(r"\.(xyz|top|tk|club|info|ru|ml|ga|cf|gq|work|click|link|pw|cc|biz)$")
SHORT = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy"}
IP = re.compile(r"^[0-9]{1,3}(\.[0-9]{1,3}){3}$")
FILE = re.compile(r"\.(php|exe|zip|scr|apk|html?|asp|aspx|jsp)(\?|$|/)")


def features(url):
    u = url.strip().lower()
    rest = re.sub(r"^https?://", "", u)
    host = re.split(r"[/?#]", rest)[0]
    hostname = host.split("@")[-1].split(":")[0]
    path = rest[len(host):]
    n = max(len(u), 1)
    digits = len(re.findall(r"[0-9]", u))
    kw = sum(1 for k in KEYWORDS if k in u)
    return [
        math.log1p(len(u)), math.log1p(len(hostname)), math.log1p(len(path)),
        hostname.count("."), hostname.count("-"),
        digits / n, len(re.findall(r"[0-9]", hostname)),
        1 if "@" in u else 0, 1 if IP.match(hostname) else 0, 1 if u.startswith("https") else 0,
        path.count("/"), len(re.findall(r"[?&=]", u)), u.count("%"),
        kw, 1 if BAD_TLD.search(hostname) else 0,
        1 if re.search(r":[0-9]+$", host) else 0, 1 if "//" in path else 0, 1 if FILE.search(path) else 0,
        1 if hostname.startswith("www.") else 0, 1 if path in ("", "/") else 0, path.count("."),
        1 if hostname in SHORT else 0, 1 if "http" in path else 0,
    ]


NB = 4096  # hashed word-token buckets


def fnv(s):
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def token_buckets(url):
    """Words from the domain ('h:') and from the path ('p:'), hashed into NB buckets."""
    u = url.strip().lower()
    rest = re.sub(r"^https?://", "", u)
    host = re.split(r"[/?#]", rest)[0]
    hostname = host.split("@")[-1].split(":")[0]
    path = rest[len(host):]
    out = set()
    for pre, part in (("h:", hostname), ("p:", path)):
        for t in re.split(r"[^a-z0-9]+", part):
            if 2 <= len(t) <= 25:
                out.add(fnv(pre + t) % NB)
    return sorted(out)


def build(urls, mu, sd):
    from scipy.sparse import csr_matrix, hstack
    dense = (np.array([features(u) for u in urls], dtype=float) - mu) / sd
    rows, cols = [], []
    for i, u in enumerate(urls):
        for c in token_buckets(u):
            rows.append(i); cols.append(c)
    tok = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(urls), NB))
    return hstack([csr_matrix(dense), tok]).tocsr()


if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1]).dropna()
    df["y"] = (df["type"].str.lower() == "phishing").astype(int)
    df = df.drop_duplicates("url")
    urls_all = df["url"].tolist()
    y = df["y"].values
    utr, ute, ytr, yte = train_test_split(urls_all, y, test_size=0.2, random_state=42, stratify=y)
    Xtr_d = np.array([features(u) for u in utr], dtype=float)
    mu, sd = Xtr_d.mean(0), Xtr_d.std(0) + 1e-9
    Xtr, Xte = build(utr, mu, sd), build(ute, mu, sd)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    metrics = {
        "total": int(len(df)), "train": int(len(ytr)), "test": int(len(yte)),
        "train_acc": float(accuracy_score(ytr, clf.predict(Xtr))),
        "test_acc": float(accuracy_score(yte, pred)),
        "precision": float(precision_score(yte, pred)), "recall": float(recall_score(yte, pred)),
        "f1": float(f1_score(yte, pred)), "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }
    print(json.dumps(metrics, indent=2))
    coef = clf.coef_[0]
    nf = len(NAMES)
    model = {"names": NAMES, "mu": mu.tolist(), "sd": sd.tolist(),
             "w": coef[:nf].tolist(), "tok": [round(float(v), 4) for v in coef[nf:]],
             "nb": NB, "b": float(clf.intercept_[0]), "metrics": metrics}
    with open("model.js", "w") as f:
        f.write("// Generated by train.py - do not edit by hand\nconst MODEL = " + json.dumps(model) + ";\n")
