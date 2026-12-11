"""
Explainable Insider Threat Detection - Mini Project
Pipeline: Data -> Features -> SMOTE / SPCAGAN(simplified) -> RF / XGBoost
          -> SHAP / SIME(simplified) -> Risk levels -> SPEDIA test -> Hash-chain integrity
Run:  python insider_threat.py
"""
import os, json, hashlib, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap

SEED = 42
OUT = "results"
FEATURES = ["logins_per_day", "after_hours_logins", "weekend_logins", "files_accessed",
            "files_downloaded", "usb_events", "emails_sent", "external_emails",
            "web_visits", "job_site_visits", "new_device_count"]


# ---------------------------------------------------------------- 1. DATA
def make_cert_data(n=3000, threat_rate=0.06, seed=SEED):
    """CERT-like behavioural data (synthetic stand-in; replace with real CERT features)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < threat_rate).astype(int)
    d = {}
    d["logins_per_day"] = rng.poisson(4, n) + y * rng.poisson(2, n)
    d["after_hours_logins"] = rng.poisson(0.6, n) + y * rng.poisson(3.5, n)
    d["weekend_logins"] = rng.poisson(0.4, n) + y * rng.poisson(2, n)
    d["files_accessed"] = rng.poisson(25, n) + y * rng.poisson(30, n)
    d["files_downloaded"] = rng.poisson(5, n) + y * rng.poisson(18, n)
    d["usb_events"] = rng.poisson(0.3, n) + y * rng.poisson(3, n)
    d["emails_sent"] = rng.poisson(20, n) + y * rng.poisson(5, n)
    d["external_emails"] = rng.poisson(1.5, n) + y * rng.poisson(4, n)
    d["web_visits"] = rng.poisson(40, n) + y * rng.poisson(10, n)
    d["job_site_visits"] = rng.poisson(0.5, n) + y * rng.poisson(2.5, n)
    d["new_device_count"] = rng.poisson(0.1, n) + y * rng.poisson(1, n)
    df = pd.DataFrame(d)
    # a few noisy "hard" insiders so results are not perfect
    flip = rng.choice(np.where(y == 1)[0], size=int(0.25 * y.sum()), replace=False)
    for c in FEATURES:
        df.loc[flip, c] = rng.poisson(df[c].median() + 1, len(flip))
    df.insert(0, "user_id", [f"U{i:04d}" for i in range(n)])
    df["label"] = y
    return df


# SPEDIA-like external data: different column names, different distribution, 2 features missing
SPEDIA_MAP = {"login_count": "logins_per_day", "offhour_login": "after_hours_logins",
              "weekend_login": "weekend_logins", "file_open": "files_accessed",
              "file_copy": "files_downloaded", "usb_use": "usb_events",
              "mail_out": "emails_sent", "mail_external": "external_emails",
              "web_hits": "web_visits"}


def make_spedia_data(n=1500, threat_rate=0.08, seed=7):
    base = make_cert_data(n, threat_rate, seed)
    ext = pd.DataFrame({k: base[v] for k, v in SPEDIA_MAP.items()})
    rng = np.random.default_rng(seed)
    ext = (ext * rng.uniform(0.8, 1.3, size=ext.shape[1])).round().astype(int)  # distribution shift
    ext.insert(0, "employee", base["user_id"].str.replace("U", "E"))
    ext["is_insider"] = base["label"]
    return ext


# ---------------------------------------------------------- 2. PREPROCESSING
def preprocess(df):
    df = df.drop_duplicates(subset="user_id").copy()
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    df[FEATURES] = df[FEATURES].fillna(df[FEATURES].median())
    df["off_hour_ratio"] = df["after_hours_logins"] / (df["logins_per_day"] + 1)  # engineered
    return df


ALL_FEATURES = FEATURES + ["off_hour_ratio"]


# ----------------------------------------------- 3. IMBALANCE HANDLING
def spcagan_simplified(X_min, n_new, seed=SEED):
    """Simplified stand-in for SPCAGAN: PCA-space Gaussian generator for minority class.
    (The real SPCAGAN is a GAN; this keeps the mini project light and CPU-only.)"""
    rng = np.random.default_rng(seed)
    pca = PCA(n_components=min(5, X_min.shape[1]), random_state=seed).fit(X_min)
    Z = pca.transform(X_min)
    Znew = rng.normal(Z.mean(0), Z.std(0), size=(n_new, Z.shape[1]))
    Xnew = pca.inverse_transform(Znew)
    return np.clip(Xnew, 0, None)


def build_configs(X_train, y_train):
    """Four data configurations. Augmentation is applied to TRAIN data only."""
    cfg = {"Original": (X_train, y_train)}
    Xs, ys = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
    cfg["SMOTE"] = (Xs, ys)
    Xm = X_train[y_train == 1]
    n_need = int((y_train == 0).sum() - (y_train == 1).sum())
    Xg = spcagan_simplified(Xm, n_need)
    cfg["SPCAGAN"] = (np.vstack([X_train, Xg]), np.concatenate([y_train, np.ones(n_need, int)]))
    Xc = spcagan_simplified(Xs[ys == 1], n_need // 2, seed=SEED + 1)
    cfg["SMOTE+SPCAGAN"] = (np.vstack([Xs, Xc]), np.concatenate([ys, np.ones(len(Xc), int)]))
    return cfg


# ---------------------------------------------------------- 4. MODELS
def get_models():
    return {"RandomForest": RandomForestClassifier(n_estimators=150, random_state=SEED),
            "XGBoost": XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1,
                                     eval_metric="logloss", random_state=SEED)}


def evaluate(model, X, y):
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC_AUC": roc_auc_score(y, prob), "TP": tp, "FP": fp, "FN": fn, "TN": tn}


# ------------------------------------------------------ 5. EXPLAINABILITY
def shap_explain(model, X_df):
    sv = shap.TreeExplainer(model).shap_values(X_df)
    if isinstance(sv, list):
        sv = sv[1]
    elif getattr(sv, "ndim", 2) == 3:
        sv = sv[:, :, 1]
    return np.asarray(sv)


def sime_simplified(model, x_row, X_ref, n=300, seed=SEED):
    """Simplified local explainer (SIME-style): perturb one record, fit a small linear
    surrogate on model output, return the weight of each feature."""
    rng = np.random.default_rng(seed)
    scale = X_ref.std(axis=0).replace(0, 1).values
    P = x_row.values + rng.normal(0, 0.5, size=(n, len(x_row))) * scale
    P = np.clip(P, 0, None)
    pr = model.predict_proba(pd.DataFrame(P, columns=X_ref.columns))[:, 1]
    w = Ridge(alpha=1.0).fit((P - x_row.values) / scale, pr).coef_
    return pd.Series(w, index=X_ref.columns).sort_values(key=abs, ascending=False)


# ------------------------------------------------------ 6. RISK LEVELS
ACTIONS = {"Low": "Continue monitoring user activity",
           "Medium": "Review recent activity and access permissions",
           "High": "Investigate file transfers and USB usage; review account",
           "Critical": "Verify account immediately; urgent analyst review"}


def risk_score(prob, row):
    rules = 0
    rules += row["after_hours_logins"] >= 3
    rules += row["files_downloaded"] >= 15
    rules += row["usb_events"] >= 2
    rules += row["new_device_count"] >= 1
    return round(0.5 * prob + 0.5 * rules / 4, 3)


def risk_level(score):
    if score >= 0.75: return "Critical"
    if score >= 0.60: return "High"
    if score >= 0.30: return "Medium"
    return "Low"


# -------------------------------------------- 7. HASH-CHAIN INTEGRITY
def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class SimpleBlockchain:
    """Tiny tamper-evident ledger: each block stores a file hash + previous block hash."""
    def __init__(self):
        self.chain = []
        self._add({"note": "genesis"}, "0" * 64)

    @staticmethod
    def _block_hash(b):
        body = {k: b[k] for k in ("index", "timestamp", "data", "prev_hash")}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def _add(self, data, prev):
        b = {"index": len(self.chain), "timestamp": time.time(), "data": data, "prev_hash": prev}
        b["hash"] = self._block_hash(b)
        self.chain.append(b)

    def register(self, dataset_id, version, path):
        self._add({"dataset_id": dataset_id, "version": version, "file_hash": file_hash(path)},
                  self.chain[-1]["hash"])

    def chain_valid(self):
        for i, b in enumerate(self.chain):
            if b["hash"] != self._block_hash(b): return False
            if i and b["prev_hash"] != self.chain[i - 1]["hash"]: return False
        return True

    def verify_file(self, dataset_id, path):
        rec = [b for b in self.chain if b["data"].get("dataset_id") == dataset_id][-1]
        return "MATCH" if rec["data"]["file_hash"] == file_hash(path) else "MISMATCH - possible tampering"


# ----------------------------------------------------------------- MAIN
def main():
    os.makedirs(OUT, exist_ok=True)
    # data
    cert = preprocess(make_cert_data())
    cert_path = os.path.join(OUT, "cert_like_data.csv")
    cert.to_csv(cert_path, index=False)
    spedia = make_spedia_data()
    spedia_path = os.path.join(OUT, "spedia_like_data.csv")
    spedia.to_csv(spedia_path, index=False)

    # integrity: register datasets
    bc = SimpleBlockchain()
    bc.register("CERT", "v1", cert_path)
    bc.register("SPEDIA", "v1", spedia_path)

    X = cert[ALL_FEATURES]; y = cert["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"Users: {len(cert)} | insiders: {int(y.sum())} ({y.mean():.1%}) | train {len(X_tr)} test {len(X_te)}")

    configs = build_configs(X_tr.values, y_tr.values)
    rows, fitted = [], {}
    for cname, (Xc, yc) in configs.items():
        for mname, model in get_models().items():
            model.fit(pd.DataFrame(Xc, columns=ALL_FEATURES), yc)
            res = evaluate(model, X_te, y_te)
            rows.append({"Config": cname, "Model": mname, **res})
            fitted[(cname, mname)] = model
    results = pd.DataFrame(rows)
    results.to_csv(f"{OUT}/model_results.csv", index=False)
    print("\n", results.round(3).to_string(index=False))

    # pick best by recall then F1
    best = results.sort_values(["Recall", "F1"], ascending=False).iloc[0]
    bkey = (best["Config"], best["Model"]); bmodel = fitted[bkey]
    print(f"\nBest configuration: {bkey}")

    # explain + risk
    prob = bmodel.predict_proba(X_te)[:, 1]
    sv = shap_explain(bmodel, X_te)
    alerts = []
    for i, (idx, row) in enumerate(X_te.iterrows()):
        if prob[i] < 0.5: continue
        sc = risk_score(prob[i], row); lvl = risk_level(sc)
        top = pd.Series(sv[i], index=ALL_FEATURES).sort_values(key=abs, ascending=False).head(3)
        alerts.append({"user_id": cert.loc[idx, "user_id"], "probability": round(prob[i], 3),
                       "risk_score": sc, "risk_level": lvl,
                       "top_reasons": "; ".join(f"{k}({v:+.2f})" for k, v in top.items()),
                       "recommended_action": ACTIONS[lvl]})
    alerts = pd.DataFrame(alerts).sort_values("risk_score", ascending=False)
    alerts.to_csv(f"{OUT}/security_alerts.csv", index=False)
    print("\nRisk level counts:\n", alerts["risk_level"].value_counts().to_string())
    print("\nTop 3 alerts:\n", alerts.head(3).to_string(index=False))

    first = X_te[prob >= 0.5].iloc[0]
    sime = sime_simplified(bmodel, first, X_tr).head(4)
    print("\nSIME (simplified) local explanation for one alert:\n", sime.round(4).to_string())

    # external SPEDIA evaluation (no retraining)
    ext = spedia.rename(columns=SPEDIA_MAP)
    for c in ALL_FEATURES:
        if c not in ext.columns:
            ext[c] = X_tr[c].median() if c in FEATURES else 0   # unmappable feature -> CERT median
    ext["off_hour_ratio"] = ext["after_hours_logins"] / (ext["logins_per_day"] + 1)
    ext_rows = []
    for mname in ["RandomForest", "XGBoost"]:
        m = fitted[(best["Config"], mname)]
        r = evaluate(m, ext[ALL_FEATURES], ext["is_insider"])
        ext_rows.append({"Model": mname, "Dataset": "SPEDIA-like (external)", **r})
        ri = results[(results.Config == best["Config"]) & (results.Model == mname)].iloc[0]
        ext_rows.append({"Model": mname, "Dataset": "CERT-like (internal test)",
                         **{k: ri[k] for k in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "TP", "FP", "FN", "TN"]}})
    ext_res = pd.DataFrame(ext_rows); ext_res.to_csv(f"{OUT}/cross_dataset_results.csv", index=False)
    print("\nCross-dataset:\n", ext_res.round(3).to_string(index=False))

    # integrity test
    print("\nIntegrity check (unchanged):", bc.verify_file("CERT", cert_path), "| chain valid:", bc.chain_valid())
    tmp = cert.copy(); tmp.loc[0, "usb_events"] += 5
    tampered = os.path.join(OUT, "cert_like_data_tampered.csv"); tmp.to_csv(tampered, index=False)
    integ = {"unchanged": bc.verify_file("CERT", cert_path),
             "tampered": bc.verify_file("CERT", tampered), "chain_valid": bc.chain_valid()}
    print("Integrity check (tampered):  ", integ["tampered"])
    bc.chain[1]["data"]["file_hash"] = "0" * 64      # simulate ledger tampering
    integ["ledger_tampered_chain_valid"] = bc.chain_valid()
    print("Chain valid after editing ledger:", integ["ledger_tampered_chain_valid"])
    json.dump(integ, open(f"{OUT}/integrity_report.json", "w"), indent=2)

    # ---- figures
    fig, ax = plt.subplots(figsize=(4, 3.2)); y.value_counts().sort_index().plot.bar(ax=ax, color=["#4c78a8", "#e45756"])
    ax.set_xticklabels(["Normal", "Insider"], rotation=0); ax.set_ylabel("Users"); ax.set_title("Class distribution")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_class_distribution.png", dpi=150); plt.close()

    piv = results.pivot(index="Config", columns="Model", values="Recall")
    ax = piv.plot.bar(figsize=(6, 3.5), rot=15, color=["#4c78a8", "#f58518"]); ax.set_ylabel("Recall")
    ax.set_title("Recall by data configuration"); ax.set_ylim(0, 1.05)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_recall_comparison.png", dpi=150); plt.close()

    cm = np.array([[best["TN"], best["FP"]], [best["FN"], best["TP"]]])
    fig, ax = plt.subplots(figsize=(4, 3.4)); ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): ax.text(j, i, int(v), ha="center", va="center", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["Normal", "Insider"]); ax.set_yticklabels(["Normal", "Insider"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix\n{bkey[1]} / {bkey[0]}")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_confusion_matrix.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for (cn, mn), m in [((best["Config"], k), fitted[(best["Config"], k)]) for k in ["RandomForest", "XGBoost"]]:
        fpr, tpr, _ = roc_curve(y_te, m.predict_proba(X_te)[:, 1]); ax.plot(fpr, tpr, label=mn)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve"); ax.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/fig_roc.png", dpi=150); plt.close()

    plt.figure(figsize=(6.2, 4)); shap.summary_plot(sv, X_te, show=False, max_display=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_shap_summary.png", dpi=150); plt.close()

    lc = alerts["risk_level"].value_counts().reindex(["Low", "Medium", "High", "Critical"]).fillna(0)
    fig, ax = plt.subplots(figsize=(4.2, 3.2)); lc.plot.bar(ax=ax, color=["#54a24b", "#eeca3b", "#f58518", "#e45756"], rot=0)
    ax.set_ylabel("Alerts"); ax.set_title("Alerts by risk level"); plt.tight_layout()
    plt.savefig(f"{OUT}/fig_risk_levels.png", dpi=150); plt.close()
    print("\nSaved all outputs in ./results")


if __name__ == "__main__":
    main()
