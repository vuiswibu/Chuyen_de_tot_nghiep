import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ===== CONFIG =====
IMG_SIZE = (224, 224)
MODEL_PATH = "face_auth_model_facenet_2.h5"

# ===== LOAD MODEL =====
def build_model():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None
    )
    x = base.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128)(x)
    output = tf.keras.layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1))(x)

    return tf.keras.Model(inputs=base.input, outputs=output)

model = build_model()
model.load_weights(MODEL_PATH)

# ===== LOAD IMAGE =====
def get_embedding(img_path):
    img = load_img(img_path, target_size=IMG_SIZE)
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    emb = model.predict(img, verbose=0)[0]
    return emb

# ===== COSINE SIM =====
def cosine(a, b):
    return np.dot(a, b)

# ===== TEST =====
def test_pair(img1, img2):
    emb1 = get_embedding(img1)
    emb2 = get_embedding(img2)

    print("Embedding 1:", emb1[:5])
    print("Embedding 2:", emb2[:5])

    sim = cosine(emb1, emb2)
    dist = np.linalg.norm(emb1 - emb2)

    print(f"Cosine similarity: {sim:.4f}")
    print(f"Euclidean distance: {dist:.4f}")
    print("-" * 50)


if __name__ == "__main__":
    # ===== TEST CASES =====

    print("=== SAME PERSON ===")
    test_pair("Elon_Musk.jpg", "t1.jpg")

    print("=== DIFFERENT PERSON ===")
    test_pair("Elon_Musk.jpg", "63131330.jpg")