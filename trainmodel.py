import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os

BASE = os.path.dirname(os.path.abspath(__file__))

# ── 1. Load dataset ────────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(BASE, 'cirrhosis.csv'))
print(f"Raw dataset shape: {df.shape}")

# ── 2. Drop rows where target 'Stage' is missing ───────────────────────────────
df.dropna(subset=['Stage'], inplace=True)
df['Stage'] = df['Stage'].astype(int)
df.drop(columns=['ID'], inplace=True, errors='ignore')

# ── 3. Encode categoricals ────────────────────────────────────────────────────
categorical_cols = df.select_dtypes(include='object').columns.tolist()
le = LabelEncoder()
for col in categorical_cols:
    df[col] = df[col].fillna('Unknown')
    df[col] = le.fit_transform(df[col])

# ── 4. Impute remaining numeric NaNs with median ──────────────────────────────
df.fillna(df.median(numeric_only=True), inplace=True)

# ── 5. Feature set: top-12 correlated + SGOT (r=0.1435, borderline) ──────────
#   Adding SGOT back — it was just below the 0.15 threshold and carries
#   clinical signal for liver damage that helps the Random Forest.
TOP_FEATURES = [
    'Hepatomegaly',  # +0.4047
    'N_Days',        # -0.3662
    'Status',        # +0.3203
    'Albumin',       # -0.3053
    'Platelets',     # -0.2472
    'Edema',         # +0.2432
    'Spiders',       # +0.2425
    'Copper',        # +0.2322
    'Prothrombin',   # +0.2065
    'Bilirubin',     # +0.2007
    'Age',           # +0.1891
    'Ascites',       # +0.1610
    'SGOT',          # +0.1435  ← added back (borderline, clinically relevant)
]

print(f"\nSelected {len(TOP_FEATURES)} features:")
print(TOP_FEATURES)

X = df[TOP_FEATURES]
y = df['Stage']
print(f"\nFeature matrix shape: {X.shape}")
print(f"Class distribution:\n{y.value_counts().sort_index()}")

# ── 6. Train/test split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 7. Scale features (for LR and GB only; RF uses raw data) ─────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── helper ────────────────────────────────────────────────────────────────────
def evaluate(name, model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    preds = model.predict(Xte)
    acc = accuracy_score(yte, preds)
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(f"  Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
    print("  Confusion Matrix:")
    print(confusion_matrix(yte, preds))
    print("  Classification Report:")
    print(classification_report(yte, preds, zero_division=0))
    return model, acc

# ── 8. Logistic Regression ────────────────────────────────────────────────────
lr_model, lr_acc = evaluate(
    "Logistic Regression",
    LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42),
    X_train_scaled, y_train, X_test_scaled, y_test
)

# ── 9. Random Forest — Improved ───────────────────────────────────────────────
#
#  Improvements applied:
#   (a) class_weight='balanced'  → penalises misclassifying rare Stage-1 more
#   (b) RandomizedSearchCV       → finds better hyperparameters automatically
#   (c) Raw (unscaled) data      → RF is scale-invariant; no need to normalise
#   (d) Wider search space       → deeper trees, more estimators, more leaf options
#
print("\n[RF] Running RandomizedSearchCV — this may take ~30 seconds...")

rf_param_dist = {
    'n_estimators':      [300, 400, 500, 600, 800],
    'max_depth':         [None, 10, 15, 20, 30],
    'min_samples_split': [2, 4, 6, 8],
    'min_samples_leaf':  [1, 2, 3],
    'max_features':      ['sqrt', 'log2', None],
    'bootstrap':         [True, False],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rf_search = RandomizedSearchCV(
    RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
    param_distributions=rf_param_dist,
    n_iter=40,               # try 40 random combinations
    cv=cv,
    scoring='accuracy',
    random_state=42,
    n_jobs=-1,
    verbose=1
)
rf_search.fit(X_train, y_train)   # ← raw unscaled data for RF

best_rf = rf_search.best_estimator_
print(f"\n[RF] Best hyperparameters found:\n  {rf_search.best_params_}")
print(f"[RF] Best CV accuracy: {rf_search.best_score_*100:.1f}%")

rf_preds = best_rf.predict(X_test)
rf_acc   = accuracy_score(y_test, rf_preds)
print(f"\n{'='*55}")
print(f"  Random Forest Classifier (Optimised)")
print(f"{'='*55}")
print(f"  Accuracy : {rf_acc:.4f}  ({rf_acc*100:.1f}%)")
print("  Confusion Matrix:")
print(confusion_matrix(y_test, rf_preds))
print("  Classification Report:")
print(classification_report(y_test, rf_preds, zero_division=0))

# ── 10. Gradient Boosting Classifier ──────────────────────────────────────────
gb_model, gb_acc = evaluate(
    "Gradient Boosting Classifier",
    GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                               max_depth=4, subsample=0.8, random_state=42),
    X_train_scaled, y_train, X_test_scaled, y_test
)

# ── 11. Pick best model ───────────────────────────────────────────────────────
candidates = [
    ("Logistic Regression",              lr_model,  lr_acc),
    ("Random Forest (Optimised)",        best_rf,   rf_acc),
    ("Gradient Boosting",                gb_model,  gb_acc),
]
best_name, best_model, best_acc = max(candidates, key=lambda x: x[2])
print(f"\nBest model: {best_name}  ({best_acc*100:.1f}%)")

# ── 12. Save model + scaler ───────────────────────────────────────────────────
#  The scaler is still saved even if RF wins (LR/GB predictions via app.py
#  may still need it; RF uses raw features at inference time in app.py).
joblib.dump(best_model, os.path.join(BASE, 'rf_model.pkl'))
joblib.dump(scaler,     os.path.join(BASE, 'scaler.pkl'))
joblib.dump(best_rf,    os.path.join(BASE, 'rf_best.pkl'))   # always keep RF
print(f"DONE: '{best_name}' and scaler saved successfully.")
print(f"      rf_best.pkl also saved (optimised RF always kept).")
