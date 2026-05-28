import cv2
import numpy as np
import tensorflow as tf
import pickle

# ===== CONFIG =====
MODEL_PATH = r"C:\Users\vuisw\AndroidStudioProjects\Chuyen_de_tot_nghiep\face-authentication-android\data_process_and_train\face_auth_model_facenet.h5"
EMBEDDINGS_PATH = r"C:\Users\vuisw\AndroidStudioProjects\Chuyen_de_tot_nghiep\face-authentication-android\data_process_and_train\embeddings.pkl"
IMAGE_PATH = r"C:\Users\vuisw\Pictures\test_image\t1.jpg"
THRESHOLD = 0.8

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

def recognize(face_embedding):
    best_name = "UNKNOWN"
    best_score = -1

    for name, data in database.items():
        if isinstance(data, dict):
            emb = data["mean"]
        else:
            emb = data

        score = cosine_similarity(face_embedding, emb)

        if score > best_score:
            best_score = score
            best_name = name

    if best_score < THRESHOLD:
        best_name = "UNKNOWN"

    return best_name, best_score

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
    name, score = recognize(embedding)

    label = f"{name} ({score:.2f})"

    color = (0,255,0) if name != "UNKNOWN" else (0,0,255)

    # ===== VẼ BOX =====
    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)

    # ===== AUTO SCALE TEXT =====
    h_img, w_img = img.shape[:2]
    font_scale = max(0.4, min(w_img, h_img) / 500)
    thickness = max(1, int(font_scale * 4))

    # ===== FIX KHÔNG TRÀN =====
    y_text = y - 10
    if y_text < 15:
        y_text = y + h + 15

    (text_w, text_h), _ = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )

    x_text = x
    if x_text + text_w > w_img:
        x_text = w_img - text_w - 5

    # ===== VẼ TEXT =====
    cv2.putText(img, label, (x_text, y_text),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

# ===== SHOW =====
cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()