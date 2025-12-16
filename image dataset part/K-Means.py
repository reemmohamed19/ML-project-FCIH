import numpy as np
import os
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from scipy.stats import mode 
OUT_DIR = "preprocessed" 

print("\n==================================================")
print("          [INFO] Loading Preprocessed Data...       ")
print("==================================================\n")

try:

    X_train = np.load(os.path.join(OUT_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(OUT_DIR, "y_train.npy"))
    X_test = np.load(os.path.join(OUT_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(OUT_DIR, "y_test.npy"))
    class_names = np.load(os.path.join(OUT_DIR, "class_names.npy"))

    print(f"Loaded X_train shape: {X_train.shape}")
    print(f"Loaded X_test shape: {X_test.shape}")
    print(f"Number of classes: {len(class_names)}")

except FileNotFoundError:
    print(f"[ERROR] Could not find preprocessed files in the '{OUT_DIR}' directory.")
    print("Please run the preprocessing script first.")
    exit()


numeric_label = LabelEncoder()
y_all = np.concatenate([y_train, y_test])
numeric_label.fit(y_all) 
y_train_enc = numeric_label.transform(y_train)
y_test_enc = numeric_label.transform(y_test)

K = len(class_names) 

print(f"Set K (Number of Clusters) = {K}")

kmeans = KMeans(n_clusters=K, init='k-means++', max_iter=1000, random_state=42, n_init=10)

print("\n[INFO] Fitting K-Means on Training Data (Clustering)...")

kmeans.fit(X_train) 

def map_clusters_to_labels(kmeans_model, X_data, y_true):
  
    
    labels = kmeans_model.predict(X_data)
    
    
    cluster_label_map = np.zeros_like(labels)
    

    for i in range(kmeans_model.n_clusters):
        
        mask = (labels == i)
 
        majority_label = mode(y_true[mask], keepdims=True).mode[0]
        
        
        cluster_label_map[mask] = majority_label
        
    return cluster_label_map


y_train_clustered = map_clusters_to_labels(kmeans, X_train, y_train_enc)

y_pred_clusters = kmeans.predict(X_test)

y_pred_test = map_clusters_to_labels(kmeans, X_test, y_test_enc)

print("\n==================================================")
print("             [INFO] Evaluation Results              ")
print("==================================================")


accuracy = accuracy_score(y_test_enc, y_pred_test)


conf_matrix = confusion_matrix(y_test_enc, y_pred_test)

print(f"K-Means Classification Accuracy on Test Set: {accuracy:.4f}")
print("\nConfusion Matrix (Rows=True Label, Columns=Predicted Label):")
print(conf_matrix)
 
print("\nMapping of numerical labels:")
for i, name in enumerate(class_names):
    print(f"Label {i}: {name}")

print("\n[INFO] K-Means implementation and evaluation complete!")
N_SAMPLES_TO_CHECK = 10 
np.random.seed(42) 

num_samples = min(N_SAMPLES_TO_CHECK, len(X_test)) 
sample_indices = np.random.choice(len(X_test), num_samples, replace=False)

print("\n==================================================")
print(f"  [INFO] Testing {num_samples} Random Samples from Test Set")
print("==================================================")
print("Index | True Label              | Predicted Label         | Status")
print("-" * 65)


for i in sample_indices:
    
    true_label_enc = y_test_enc[i]
    pred_label_enc = y_pred_test[i]
    
    true_name = numeric_label.inverse_transform([true_label_enc])[0]
    pred_name = numeric_label.inverse_transform([pred_label_enc])[0]
    
    status = " CORRECT" if true_label_enc == pred_label_enc else " WRONG"
    
    print(f"{i:<5} | {true_name:<23} | {pred_name:<23} | {status}")

print("-" * 65)
print("[INFO] Individual sample testing complete.")