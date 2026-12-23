"""AI-based intrusion detection: data loading and training."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Identifiers and second label columns that would leak the answer
DROP = {"id", "flow id", "source ip", "destination ip", "src ip", "dst ip",
        "timestamp", "source port", "src port", "attack_cat"}
NORMAL = {"benign", "normal", "0"}


def demo_data(n=6000, seed=42):
    """Synthetic flows for testing the app. Not for reporting results."""
    rng = np.random.default_rng(seed)
    # mean: duration(s), packets/s, bytes/packet, SYN ratio, distinct ports
    profiles = {"BENIGN": (20, 50, 600, .10, 3), "DoS": (5, 900, 120, .60, 2),
                "PortScan": (1, 200, 60, .80, 80), "BruteForce": (8, 120, 200, .30, 1)}
    cols = ["duration", "packets_per_s", "bytes_per_packet", "syn_ratio", "distinct_ports"]
    frames = []
    for (label, means), share in zip(profiles.items(), [.70, .15, .10, .05]):
        m = int(n * share)
        x = np.array(means) * rng.lognormal(0, .6, (m, len(cols)))
        f = pd.DataFrame(x, columns=cols)
        f["Label"] = label
        frames.append(f)
    return pd.concat(frames).sample(frac=1, random_state=seed).reset_index(drop=True)


def prepare(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    label = next((c for c in df.columns if c.lower() == "label"), None)
    if label is None:
        raise ValueError("The CSV needs a column named 'Label'.")
    df = df.replace([np.inf, -np.inf], np.nan).drop_duplicates()
    df = df.dropna(subset=[label])
    y = df[label].astype(str).str.strip()
    X = df.drop(columns=[c for c in df.columns if c == label or c.lower() in DROP])
    X = X.select_dtypes("number")  # text fields are skipped
    return X, y


def train(df):
    X, y = prepare(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, stratify=y, random_state=42)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    A, B = imp.transform(Xtr), imp.transform(Xte)
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                n_jobs=-1, random_state=42).fit(A, ytr)
    normal = ytr.str.lower().isin(NORMAL).to_numpy()
    if not normal.any():
        raise ValueError("No normal traffic found (label BENIGN, Normal or 0).")
    iso = IsolationForest(contamination=.02, random_state=42).fit(A[normal])

    pred = rf.predict(B)
    truth_normal = yte.str.lower().isin(NORMAL).to_numpy()
    pred_normal = pd.Series(pred).str.lower().isin(NORMAL).to_numpy()
    results = Xte.reset_index(drop=True)
    results.insert(0, "actual", yte.to_numpy())
    results.insert(1, "predicted", pred)
    results.insert(2, "confidence", rf.predict_proba(B).max(axis=1).round(3))
    results.insert(3, "unusual", iso.predict(B) == -1)
    labels = list(rf.classes_)
    return {
        "results": results,
        "report": pd.DataFrame(classification_report(yte, pred, output_dict=True,
                                                     zero_division=0)).T.round(3),
        "matrix": pd.DataFrame(confusion_matrix(yte, pred, labels=labels),
                               index=labels, columns=labels),
        "false_positive_rate": float((~pred_normal[truth_normal]).mean()),
        "importance": pd.Series(rf.feature_importances_, index=X.columns).nlargest(10),
    }


if __name__ == "__main__":
    import sys
    out = train(pd.read_csv(sys.argv[1], low_memory=False) if len(sys.argv) > 1 else demo_data())
    print(out["report"], out["matrix"], sep="\n\n")
    print(f"\nFalse positive rate: {out['false_positive_rate']:.2%}")
