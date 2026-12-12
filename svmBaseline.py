import numpy as np
from sklearn.svm import SVC   # Support Vector Classifier
from sklearn.preprocessing import StandardScaler   # normalize to have mean of 0, variance of 1
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from configg import MODULATIONS


def extract_cumulant_features(X):
    """
    Extract features (m2: power, m3 : skewness, m4: peak, m6: high order moment) fom X signal"""
    feats = []
    for x in X:
        x = x.astype(np.float64)
        x = x - np.mean(x)
        m2 = np.mean(x**2) + 1e-12
        m3 = np.mean(x**3)
        m4 = np.mean(x**4)
        m6 = np.mean(x**6)

        c2 = m2
        c4 = m4 - 3.0 * (m2**2)
        c6 = m6 - 15.0 * m4 * m2 + 30.0 * (m2**3)
        kurt_norm = c4 / (c2**2)
        c6_norm = c6 / (c2**3)
        skew_norm = m3 / (c2**1.5)

        dx = np.diff(x)
        dx_std = np.std(dx)
        dx_kurt = np.mean((dx - np.mean(dx))**4) / ((np.mean(dx**2) + 1e-12)**2)

        crest = np.max(np.abs(x)) / np.sqrt(c2)

        feats.append([c2, c4, c6, kurt_norm, c6_norm, skew_norm, dx_std, dx_kurt, crest])
    return np.array(feats, dtype=np.float32)


def run_cumulant_svm(X_train, y_train, X_test, y_test, c_val=10.0, gamma='scale'):
    F_train = extract_cumulant_features(X_train)
    F_test = extract_cumulant_features(X_test)

    clf = make_pipeline(
        StandardScaler(),
        SVC(C=c_val, kernel='rbf', gamma=gamma, random_state=42)
    )
    clf.fit(F_train, y_train)
    preds = clf.predict(F_test)

    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    cap16_idx = MODULATIONS.index('CAP-16')
    cap64_idx = MODULATIONS.index('CAP-64')
    cap_mask = np.isin(y_test, [cap16_idx, cap64_idx])
    cap_pair_acc = accuracy_score(y_test[cap_mask], preds[cap_mask]) if np.any(cap_mask) else np.nan

    print(f"Cumulant+SVM Overall Test Accuracy: {acc:.4f}")
    print(f"Cumulant+SVM CAP-16 vs CAP-64 Pairwise Accuracy: {cap_pair_acc:.4f}")
    print(classification_report(y_test, preds, target_names=MODULATIONS, digits=4))
    return acc, cap_pair_acc, cm