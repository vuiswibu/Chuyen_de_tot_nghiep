import cv2
import numpy as np
import tensorflow as tf
import pickle
import os

# ===== CONFIG =====
MODEL_PATH = r"C:\Users\vuisw\AndroidStudioProjects\Chuyen_de_tot_nghiep\face-authentication-android\data_process_and_train\face_auth_model_facenet.h5"
EMBEDDINGS_PATH = r"C:\Users\vuisw\AndroidStudioProjects\Chuyen_de_tot_nghiep\face-authentication-android\data_process_and_train\embeddings.pkl"
IMAGE_PATH = r"C:\Users\vuisw\Pictures\test_image\63136126.jpg"
THRESHOLD = 0.8
# 63131330

# ===== BUILD MODEL (KHÔNG dùng Lambda) =====
def build_model():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None
    )

    x = base.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation=None)(x)
    x = tf.keras.layers.UnitNormalization(axis=1)(x)

    return tf.keras.models.Model(inputs=base.input, outputs=x)


print("Đang build model...")
model = build_model()

print("Đang load weights...")
model.load_weights(MODEL_PATH)

print("Model OK!")


# ===== LOAD DATABASE =====
with open(EMBEDDINGS_PATH, "rb") as f:
    database = pickle.load(f)


# ===== FACE DETECTOR =====
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
)


# ===== COSINE =====
def cosine_similarity(a, b):
    return np.dot(a, b)


def recognize(face_embedding, top_k=5):
    scores = []

    for name, data in database.items():
        # hỗ trợ cả database mới và cũ
        if isinstance(data, dict):
            emb = data["mean"]
        else:
            emb = data

        score = cosine_similarity(face_embedding, emb)
        scores.append((name, score))

    # sắp xếp giảm dần
    scores.sort(key=lambda x: x[1], reverse=True)

    top_results = scores[:top_k]

    best_name, best_score = top_results[0]

    # check threshold
    if best_score > THRESHOLD:
        return best_name, best_score, top_results
    else:
        return "UNKNOWN", best_score, top_results

# ===== LOAD IMAGE =====
img = cv2.imread(IMAGE_PATH)

if img is None:
    print("Không đọc được ảnh!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 5)

for (x, y, w, h) in faces:
    face = img[y:y+h, x:x+w]

    face = cv2.resize(face, (224, 224))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face / 255.0
    face = np.expand_dims(face, axis=0)

    embedding = model.predict(face, verbose=0)[0]

    # ✅ nhận đủ 3 giá trị
    name, score, top_results = recognize(embedding)

    label = f"{name} ({score:.2f})"

    # vẽ bounding box
    color = (0,255,0) if name != "UNKNOWN" else (0,0,255)
    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)

    cv2.putText(img, label, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # ===== IN TOP MATCHES =====
    print("\nTop matches:")
    for n, s in top_results:
        print(f"{n}: {s:.3f}")

    # ===== HIỂN THỊ TOP MATCHES TRÊN ẢNH =====
    y_offset = y - 30
    for i, (n, s) in enumerate(top_results):
        text = f"{n}: {s:.2f}"
        cv2.putText(img, text, (x, y_offset - i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()