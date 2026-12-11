"""Simple tests for the mini project. Run:  python -m pytest -v test_project.py"""
import numpy as np, pandas as pd, pytest
from sklearn.model_selection import train_test_split
import insider_threat as it


@pytest.fixture(scope="module")
def data():
    return it.preprocess(it.make_cert_data(1500))


def test_data_shape_and_imbalance(data):
    assert set(it.ALL_FEATURES).issubset(data.columns)
    assert 0.02 < data["label"].mean() < 0.12            # minority class


def test_preprocess_removes_duplicates_and_nulls():
    df = it.make_cert_data(200)
    df = pd.concat([df, df.iloc[:5]])                    # duplicates
    df.iloc[3, df.columns.get_loc("usb_events")] = np.nan
    out = it.preprocess(df)
    assert out["user_id"].is_unique and out[it.FEATURES].isna().sum().sum() == 0


def test_smote_balances_train_only(data):
    X, y = data[it.ALL_FEATURES].values, data["label"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, random_state=1)
    cfg = it.build_configs(Xtr, ytr)
    Xs, ys = cfg["SMOTE"]
    assert (ys == 0).sum() == (ys == 1).sum()
    assert len(yte) < len(ytr)                           # test untouched
    assert set(cfg) == {"Original", "SMOTE", "SPCAGAN", "SMOTE+SPCAGAN"}


def test_spcagan_non_negative(data):
    Xm = data[data.label == 1][it.ALL_FEATURES].values
    assert (it.spcagan_simplified(Xm, 50) >= 0).all()


def test_models_detect_threats(data):
    X, y = data[it.ALL_FEATURES], data["label"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, random_state=1)
    for m in it.get_models().values():
        m.fit(Xtr, ytr)
        r = it.evaluate(m, Xte, yte)
        assert r["ROC_AUC"] > 0.9 and r["Accuracy"] > 0.9


def test_shap_shape(data):
    X, y = data[it.ALL_FEATURES], data["label"]
    m = it.get_models()["RandomForest"].fit(X, y)
    assert it.shap_explain(m, X.head(10)).shape == (10, len(it.ALL_FEATURES))


def test_sime_returns_all_features(data):
    X, y = data[it.ALL_FEATURES], data["label"]
    m = it.get_models()["RandomForest"].fit(X, y)
    assert len(it.sime_simplified(m, X.iloc[0], X)) == len(it.ALL_FEATURES)


@pytest.mark.parametrize("score,level", [(0.1, "Low"), (0.35, "Medium"), (0.65, "High"), (0.9, "Critical")])
def test_risk_levels(score, level):
    assert it.risk_level(score) == level
    assert it.ACTIONS[level]


def test_risk_score_increases_with_indicators():
    calm = pd.Series(dict(after_hours_logins=0, files_downloaded=1, usb_events=0, new_device_count=0))
    bad = pd.Series(dict(after_hours_logins=5, files_downloaded=30, usb_events=4, new_device_count=2))
    assert it.risk_score(0.9, bad) > it.risk_score(0.9, calm)


def test_blockchain_detects_tampering(tmp_path):
    f = tmp_path / "d.csv"; f.write_text("a,b\n1,2\n")
    bc = it.SimpleBlockchain(); bc.register("D", "v1", str(f))
    assert bc.verify_file("D", str(f)) == "MATCH" and bc.chain_valid()
    f.write_text("a,b\n1,3\n")
    assert "MISMATCH" in bc.verify_file("D", str(f))
    bc.chain[1]["data"]["file_hash"] = "x"
    assert not bc.chain_valid()


def test_cross_dataset_mapping():
    sp = it.make_spedia_data(300)
    mapped = sp.rename(columns=it.SPEDIA_MAP)
    assert set(it.SPEDIA_MAP.values()).issubset(mapped.columns)
