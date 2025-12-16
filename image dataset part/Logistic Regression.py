import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, log_loss
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ----------------------------------------------------------------------
# 0. Load preprocessed data
# ----------------------------------------------------------------------
OUT_DIR = "preprocessed"

X_train = np.load(os.path.join(OUT_DIR, "X_train.npy"))
y_train = np.load(os.path.join(OUT_DIR, "y_train.npy"))
X_val = np.load(os.path.join(OUT_DIR, "X_val.npy"))
y_val = np.load(os.path.join(OUT_DIR, "y_val.npy"))
X_test = np.load(os.path.join(OUT_DIR, "X_test.npy"))
y_test = np.load(os.path.join(OUT_DIR, "y_test.npy"))
class_names = np.load(os.path.join(OUT_DIR, "class_names.npy"))

# Encode labels
le = LabelEncoder()
y_all = np.concatenate([y_train, y_val, y_test])
le.fit(y_all)
y_train_enc = le.transform(y_train)
y_val_enc = le.transform(y_val)
y_test_enc = le.transform(y_test)

n_classes = len(class_names)

# ----------------------------------------------------------------------
# 1. Logistic Regression with Loss Tracking
# ----------------------------------------------------------------------
print("\n==================================================")
print("      [INFO] Training Logistic Regression...      ")
print("==================================================\n")

# Logistic Regression مع warm_start=True لتتبع loss
log_reg = LogisticRegression(
    solver='lbfgs',
    max_iter=1,
    warm_start=True,
    random_state=42
)


train_losses = []
val_losses = []
n_epochs = 200  # عدد "epochs" تقريبي للتدريب التدريجي

for epoch in range(n_epochs):
    log_reg.fit(X_train, y_train_enc)
    
    # التنبؤ بالاحتمالات لحساب Log Loss
    y_train_prob = log_reg.predict_proba(X_train)
    y_val_prob = log_reg.predict_proba(X_val)
    
    loss_train = log_loss(y_train_enc, y_train_prob)
    loss_val = log_loss(y_val_enc, y_val_prob)
    
    train_losses.append(loss_train)
    val_losses.append(loss_val)
    
    if (epoch+1) % 20 == 0 or epoch == 0:
        print(f"Epoch {epoch+1}/{n_epochs}  Train Loss: {loss_train:.4f}, Val Loss: {loss_val:.4f}")

# ----------------------------------------------------------------------
# 2. Evaluate on Test Set
# ----------------------------------------------------------------------
y_pred_log = log_reg.predict(X_test)
accuracy_log = accuracy_score(y_test_enc, y_pred_log)
conf_matrix_log = confusion_matrix(y_test_enc, y_pred_log)

print("\n==================================================")
print(f"Logistic Regression Accuracy on Test Set: {accuracy_log:.4f}")
print("Confusion Matrix (Rows=True Label, Columns=Predicted Label):")
print(conf_matrix_log)

# ----------------------------------------------------------------------
# 3. Plot Loss Curve
# ----------------------------------------------------------------------
plt.figure(figsize=(8,6))
plt.plot(range(1, n_epochs+1), train_losses, label="Train Loss")
plt.plot(range(1, n_epochs+1), val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Log Loss")
plt.title("Loss Curve - Logistic Regression")
plt.legend()
plt.grid(True)
plt.show()

# ----------------------------------------------------------------------
# 4. Plot Confusion Matrix (Heatmap)
# ----------------------------------------------------------------------
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_log, annot=True, fmt='d',
            xticklabels=class_names,
            yticklabels=class_names, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

# ----------------------------------------------------------------------
# 5. ROC Curve (One-vs-Rest)
# ----------------------------------------------------------------------
y_test_bin = label_binarize(y_test_enc, classes=range(n_classes))
y_score = log_reg.predict_proba(X_test)

plt.figure(figsize=(8,6))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{class_names[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend()
plt.grid(True)
plt.show()

print("\n[INFO] Logistic Regression implementation and evaluation complete!")
print("Hyperparameters used:")
print(f" - Solver: {log_reg.solver}")
print(f" - Max Iterations per step: 1 (with warm_start=True, epochs={n_epochs})")
print(f" - Number of classes: {len(class_names)} (Multiclass Logistic Regression)")
# --- 6. Quick Qualitative Test ---
print("\n[INFO] Quick Qualitative Test (Sample from Test Set):")

# لتحميل بعض العينات الأصلية (إذا كانت متوفرة لديك أو يجب إعادة تحميلها)
# بما أننا لا نملك ملف الصور الأصلية في هذا الكود، سنركز على تنبؤ الأرقام:

sample_indices = [0, 1, 2, 3, 4, 5] # اختر بعض العينات العشوائية من الاختبار
for i in sample_indices:
    true_label_idx = y_test_enc[i]
    pred_label_idx = y_pred_log[i]
    
    true_name = le.inverse_transform([true_label_idx])[0]
    pred_name = le.inverse_transform([pred_label_idx])[0]
    
    status = "CORRECT" if true_label_idx == pred_label_idx else f"WRONG (Predicted: {pred_name})"
    
    print(f"Sample {i}: True Label: {true_name}, Prediction: {pred_name} [{status}]")