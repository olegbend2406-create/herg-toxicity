import pandas as pd
from data import prepare_chem, canonical_without_duplicates, scaffold_split
from features import build_features, DESCRIPTORS
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix)
import joblib
from sklearn.decomposition import PCA
import numpy as np
from config import THRESHOLD


def train_model(estimator, X_train, Y_train, descriptors):

    preprocessor = ColumnTransformer(
    transformers=[('scale', MinMaxScaler(), descriptors)],
    remainder='passthrough')
    preprocessor.set_output(transform="pandas")
    pipe = Pipeline([('prep', preprocessor),
                 ('model', estimator)])

    pipe.fit(X_train, Y_train)

    return pipe

def metric_eval(model, X_valid, Y_valid, threshold=THRESHOLD):

    y_proba = model.predict_proba(X_valid)[:, 1]
    verdict = (y_proba >= threshold).astype(int)
    metrics = {
    "Model": f"{model.named_steps['model']}",
    "Accuracy": accuracy_score(Y_valid, verdict),
    "MCC": matthews_corrcoef(Y_valid, verdict),
    "ROC-AUC": roc_auc_score(Y_valid, y_proba),
    "PR-AUC": average_precision_score(Y_valid, y_proba),
    'Threshold': threshold}

    for name, val in metrics.items():
        if isinstance(val, str):
            print(f"{name:10s}: {val}")
        else:
            print(f"{name:10s}: {val:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(Y_valid, verdict))

    print("\nClassification report:")
    print(classification_report(Y_valid, verdict, target_names=["Non-toxic (0)", "Toxic (1)"]))

    return metrics

def train_PCA(X_train, Y_train):
    space = Pipeline([('scale', MinMaxScaler()),
                      ('pca', PCA(n_components=2, random_state=42))])
    coords = space.fit_transform(X_train[DESCRIPTORS])
    table = pd.DataFrame(coords, columns=['X', 'Y'])
    table['ACTIVITY'] = Y_train
    return table, space

def threshold_scan(model,X_valid, Y_valid):

    thresholds = np.arange(0.05,1,0.05)

    metrics = []
    y_proba = model.predict_proba(X_valid)[:, 1]

    for t in thresholds:
        pred_0_1 = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(Y_valid, pred_0_1).ravel()
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        MCC = matthews_corrcoef(Y_valid, pred_0_1)
        final = {"sensitivity": sensitivity, "specificity": specificity, "MCC": MCC, "Threshold": round(t,2)}
        metrics.append(final)

    return metrics

if __name__ == '__main__':

    data = pd.read_csv('data/training_data_contaminated_2584.csv')
    pr_ch = prepare_chem(data)
    feat = pr_ch[pr_ch['reason'].isnull()]
    feat, stat = canonical_without_duplicates(feat)
    print(stat)
    print(len(feat))
    featured_df = build_features(feat['cleaned_mol'])
    feat['scaffold'], idx_train, idx_valid, idx_test = scaffold_split(feat['cleaned_mol'], 0.8, 0.1, 0.1)
    print(len(idx_train))
    print(len(idx_valid))
    print(len(idx_test))

    X_train = featured_df.loc[idx_train]
    X_valid = featured_df.loc[idx_valid]
    X_test = featured_df.loc[idx_test]
    Y_train = feat.loc[idx_train, 'ACTIVITY']
    Y_valid = feat.loc[idx_valid, 'ACTIVITY']
    Y_test = feat.loc[idx_test, 'ACTIVITY']

    rft = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    pipe = train_model(rft, X_train, Y_train, DESCRIPTORS)

    print('=== VALIDATION ===')
    metrics = metric_eval(pipe, X_valid, Y_valid)

    go = True
    if go:
        print('=== TEST (held-out) ===')
        test = metric_eval(pipe, X_test, Y_test)


    joblib.dump(pipe, 'models/herg_rf.joblib', compress=3)
    table_pca, pca = train_PCA(X_train, Y_train)
    joblib.dump(pca, 'models/pca.joblib')
    table_pca.to_csv('models/table_pca.csv', index=False)
    print(pca.named_steps['pca'].explained_variance_ratio_)
    scan = threshold_scan(pipe, X_valid, Y_valid)
    print(pd.DataFrame(scan))