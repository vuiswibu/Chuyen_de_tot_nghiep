import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

# ================= CONFIG =================

IMG_SIZE = (224, 224)
DATASET_DIR = r"C:\Users\vuisw\AndroidStudioProjects\Chuyen_de_tot_nghiep\face-authentication-android\data_process_and_train\processed_data"
MODEL_PATH = r"face_auth_model_facenet.h5"

# ================= LOAD DATA =================

def load_data(data_dir):
    images = []
    labels = []
    class_names = []

    for label, person in enumerate(sorted(os.listdir(data_dir))):
        person_dir = os.path.join(data_dir, person)
        if os.path.isdir(person_dir):
            class_names.append(person)
            for file in os.listdir(person_dir):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    path = os.path.join(person_dir, file)
                    img = load_img(path, target_size=IMG_SIZE)
                    img = img_to_array(img) / 255.0
                    images.append(img)
                    labels.append(label)
    return np.array(images), np.array(labels), class_names


# ================= BUILD MODEL =================

def create_model():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None
    )
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128)(x)
    output = layers.Lambda(
        lambda x: tf.math.l2_normalize(x, axis=1)
    )(x)
    return models.Model(inputs=base.input, outputs=output)

# ================= LOAD MODEL =================

print("Loading model...")
model = create_model()
model.load_weights(MODEL_PATH)

# ================= LOAD DATA =================

print("Loading dataset...")
images, labels, class_names = load_data(DATASET_DIR)


# ================= SPLIT =================

X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)


# ================= CREATE EMBEDDINGS =================

print("Creating embeddings...")
train_embeddings = model.predict(X_train, verbose=0)
test_embeddings = model.predict(X_test, verbose=0)
# dùng cho distance analysis
all_embeddings = model.predict(images, verbose=0)


# ================= KNN =================
print("Training KNN...")
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(train_embeddings, y_train)

# ================= PREDICT =================
y_pred = knn.predict(test_embeddings)
# ================= METRICS =================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average='macro'
)

recall = recall_score(
    y_test,
    y_pred,
    average='macro'
)

f1 = f1_score(
    y_test,
    y_pred,
    average='macro'
)

print("\n===== RESULT =====")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")


# ================= CLASSIFICATION REPORT =================

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[class_names[i] for i in sorted(set(labels))]
    )
)


# ================= CONFUSION MATRIX =================

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(14, 12))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    linewidths=0.5,
    linecolor='white'
)

plt.title("Confusion Matrix", fontsize=16)
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("Actual Label", fontsize=12)
plt.tight_layout()
plt.show()


# ================= F1 SCORE GRAPH =================

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

f1_scores = []
f1_class_names = []

for i in range(len(class_names)):
    if str(i) in report:
        f1_scores.append(report[str(i)]['f1-score'])
        f1_class_names.append(class_names[i])
plt.figure(figsize=(14, 6))

bars = plt.bar(
    f1_class_names,
    f1_scores,
    color='skyblue',
    edgecolor='black',
    alpha=0.8
)

plt.ylim(0, 1.05)
plt.xlabel("Student ID")
plt.ylabel("F1-score")
plt.title("F1-score For Each Class")
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()

# =========================================================
# DISTANCE ANALYSIS
# =========================================================

same_distances = []
different_distances = []
print("\nCalculating embedding distances...")
for i in range(len(all_embeddings)):
    for j in range(i + 1, len(all_embeddings)):
        emb1 = all_embeddings[i]
        emb2 = all_embeddings[j]
        label1 = labels[i]
        label2 = labels[j]
        # Euclidean Distance
        dist = np.linalg.norm(emb1 - emb2)
        if label1 == label2:
            same_distances.append(dist)
        else:
            different_distances.append(dist)

# =========================================================
# DISTANCE RESULT
# =========================================================

print("\n===== DISTANCE RESULT =====")
print(f"Average distance (same person)      : {np.mean(same_distances):.4f}")
print(f"Average distance (different person) : {np.mean(different_distances):.4f}")

# =========================================================
# HISTOGRAM
# =========================================================

plt.figure(figsize=(10, 6))
plt.hist(
    same_distances,
    bins=50,
    alpha=0.6,
    label='Same Person'
)
plt.hist(
    different_distances,
    bins=50,
    alpha=0.6,
    label='Different Person'
)
plt.xlabel("Euclidean Distance")
plt.ylabel("Frequency")
plt.title("Embedding Distance Distribution")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================
# THRESHOLD ANALYSIS
# =========================================================

thresholds = np.arange(0.2, 2.0, 0.05)
accuracies = []
print("\n===== THRESHOLD ANALYSIS =====")

for threshold in thresholds:
    verify_true = []
    verify_pred = []
    for i in range(len(all_embeddings)):
        for j in range(i + 1, len(all_embeddings)):
            emb1 = all_embeddings[i]
            emb2 = all_embeddings[j]
            label1 = labels[i]
            label2 = labels[j]
            dist = np.linalg.norm(emb1 - emb2)
            # Ground Truth
            if label1 == label2:
                verify_true.append(1)
            else:
                verify_true.append(0)
            if dist < threshold:
                verify_pred.append(1)
            else:
                verify_pred.append(0)
    acc = accuracy_score(verify_true, verify_pred)
    accuracies.append(acc)
    print(f"Threshold = {threshold:.2f} -> Accuracy = {acc:.4f}")

# =========================================================
# BEST THRESHOLD
# =========================================================
best_index = np.argmax(accuracies)
best_threshold = thresholds[best_index]
best_accuracy = accuracies[best_index]
print("\n===== BEST THRESHOLD =====")
print(f"Best Threshold: {best_threshold:.2f}")
print(f"Best Accuracy : {best_accuracy:.4f}")
# =========================================================
# THRESHOLD GRAPH
# =========================================================
plt.figure(figsize=(10, 6))
plt.plot(
    thresholds,
    accuracies,
    marker='o',
    linewidth=2
)
plt.axvline(
    x=best_threshold,
    linestyle='--',
    alpha=0.7
)
plt.xlabel("Threshold")
plt.ylabel("Accuracy")
plt.title("Threshold Analysis")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()