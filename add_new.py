import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import pickle
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ================= CONFIG =================
IMG_SIZE = (224, 224)

MODEL_PATH = r'C:\Users\vuisw\AndroidStudioProjects\Chuyen_de_tot_nghiep\face-authentication-android\data_process_and_train\face_auth_model_facenet.h5'
PKL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'embeddings.pkl')
NEW_PERSON_DIR = r'C:\Users\vuisw\AndroidStudioProjects\Chuyen_de_tot_nghiep\face-authentication-android\data_process_and_train\new_person'


# ================= BUILD MODEL =================
def build_model():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None
    )

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128)(x)
    output = layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1))(x)

    return models.Model(inputs=base.input, outputs=output)


# ================= LOAD MODEL =================
def load_model_weights():
    model = build_model()
    model.load_weights(MODEL_PATH)
    return model


# ================= LOAD PKL =================
def load_database():
    if os.path.exists(PKL_PATH):
        with open(PKL_PATH, 'rb') as f:
            return pickle.load(f)
    return {}


# ================= SAVE PKL =================
def save_database(db):
    with open(PKL_PATH, 'wb') as f:
        pickle.dump(db, f)


# ================= CREATE EMBEDDING =================
def create_embedding_for_person(model, folder):
    vectors = []

    for img_name in os.listdir(folder):
        if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(folder, img_name)

            img = load_img(path, target_size=IMG_SIZE)
            img = img_to_array(img) / 255.0
            img = np.expand_dims(img, axis=0)

            emb = model.predict(img, verbose=0)
            vectors.append(emb[0])

    if len(vectors) == 0:
        return None

    avg = np.mean(vectors, axis=0)
    avg = avg / np.linalg.norm(avg)
    return avg


# ================= MAIN =================
def add_new_people():
    print("Loading model...")
    model = load_model_weights()

    print("Loading existing database...")
    db = load_database()

    # 👉 duyệt từng folder (mỗi folder = 1 người)
    for person_name in os.listdir(NEW_PERSON_DIR):
        person_path = os.path.join(NEW_PERSON_DIR, person_name)

        if not os.path.isdir(person_path):
            continue

        print(f"Processing {person_name}...")

        emb = create_embedding_for_person(model, person_path)

        if emb is None:
            print(f"No valid images for {person_name}")
            continue

        if person_name in db:
            print(f"{person_name} already exists → overwrite")

        db[person_name] = emb

    save_database(db)
    print("✅ Done adding new people!")


if __name__ == "__main__":
    add_new_people()