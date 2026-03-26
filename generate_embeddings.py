import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import pickle
import logging
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ================= CONFIG =================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

IMG_SIZE = (224, 224)
DATA_DIR = r'C:\Users\vuisw\AndroidStudioProjects\Chuyen_de_tot_nghiep\face-authentication-android\data_process_and_train\processed_data'
MODEL_PATH = r'C:\Users\vuisw\AndroidStudioProjects\Chuyen_de_tot_nghiep\face-authentication-android\data_process_and_train\face_auth_model_facenet.h5'
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'embeddings.pkl')


# ================= HÀM XÂY DỰNG LẠI MODEL =================
def build_model_for_inference():
    # Phải giống hệt cấu trúc lúc train
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation=None)(x)
    output = layers.UnitNormalization(axis=1)(x)

    return models.Model(inputs=base.input, outputs=output)


def create_embeddings():
    logging.info("Đang khởi tạo cấu trúc model...")
    model = build_model_for_inference()

    logging.info("Đang nạp trọng số (weights) từ file .h5...")
    try:
        model.load_weights(MODEL_PATH)
    except Exception as e:
        logging.error(f"Lỗi khi load weights: {e}")
        logging.info("Thử load bằng phương pháp phụ...")
        # Nếu load_weights trực tiếp lỗi, ta load model cũ rồi copy weights sang
        legacy_model = tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False, custom_objects={'tf': tf})
        model.set_weights(legacy_model.get_weights())

    database = {}

    if not os.path.exists(DATA_DIR):
        logging.error(f"Đường dẫn database không tồn tại: {DATA_DIR}")
        return

    subfolders = [f for f in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, f))]

    for mssv in subfolders:
        mssv_dir = os.path.join(DATA_DIR, mssv)
        img_vectors = []
        logging.info(f"Đang xử lý MSSV: {mssv}")

        for img_name in os.listdir(mssv_dir):
            if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(mssv_dir, img_name)
                img = load_img(img_path, target_size=IMG_SIZE)
                img = img_to_array(img) / 255.0
                img = np.expand_dims(img, axis=0)

                # Dự đoán vector đặc trưng
                embedding = model.predict(img, verbose=0)
                img_vectors.append(embedding[0])

        if img_vectors:
            # Tính vector trung bình và chuẩn hóa lại
            avg_vector = np.mean(img_vectors, axis=0)
            avg_vector = avg_vector / np.linalg.norm(avg_vector)
            database[mssv] = avg_vector

    with open(OUTPUT_PATH, 'wb') as f:
        pickle.dump(database, f)

    logging.info(f"Thành công! File đã lưu tại: {OUTPUT_PATH}")


if __name__ == "__main__":
    create_embeddings()