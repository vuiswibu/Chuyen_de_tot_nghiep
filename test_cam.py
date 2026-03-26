import cv2
import numpy as np
import tensorflow as tf
import pickle
import time

# ===== CONFIG =====
MODEL_PATH = "face_auth_model_facenet.h5"
EMBEDDINGS_PATH = "embeddings.pkl"
THRESHOLD = 0.5
TOP_K = 3

# ===== BUILD MODEL =====
def build_model():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None
    )

    x = base.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation=None)(x)

    # Normalize embedding (rất quan trọng)
    x = tf.keras.layers.UnitNormalization(axis=1)(x)

    return tf.keras.models.Model(inputs=base.input, outputs=x)

print("Đang build model...")
model = build_model()

print("Đang load weights...")
model.load_weights(MODEL_PATH)
print("Model sẵn sàng!")

# ===== LOAD DATABASE =====
with open(EMBEDDINGS_PATH, "rb") as f:
    database = pickle.load(f)

print(f"Loaded {len(database)} identities")

# ===== FACE DETECTOR =====
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
)

# ===== COSINE SIMILARITY =====
def cosine_similarity(a, b):
    return np.dot(a, b)

# ===== TOP-K RECOGNITION =====
def recognize_top_k(face_embedding, top_k=3):
    scores = []

    for name, db_emb in database.items():
        score = cosine_similarity(face_embedding, db_emb)
        scores.append((name, score))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    return scores[:top_k]

# ===== CAMERA =====
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Không mở được camera!")
    exit()

print("Nhấn 'q' để thoát")

last_print_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # ===== PREPROCESS =====
        face = cv2.resize(face, (224, 224))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=0)

        # ===== EMBEDDING =====
        embedding = model.predict(face, verbose=0)[0]

        # ===== TOP-K =====
        top_results = recognize_top_k(embedding, TOP_K)

        best_name, best_score = top_results[0]

        # ===== LABEL =====
        if best_score > THRESHOLD:
            label = f"{best_name} ({best_score:.2f})"
            color = (0, 255, 0)
        else:
            label = f"? ({best_score:.2f})"
            color = (0, 0, 255)

        # ===== DRAW =====
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # ===== PRINT TERMINAL (1s/lần) =====
        current_time = time.time()
        if current_time - last_print_time > 1:
            print("\n===== TOP MATCHES =====")
            for name, score in top_results:
                print(f"{name}: {score:.4f}")
            last_print_time = current_time

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()