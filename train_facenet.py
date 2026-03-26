import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import logging
from tensorflow.keras.preprocessing.image import load_img, img_to_array, ImageDataGenerator
from sklearn.utils import shuffle

# ================= CONFIG =================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

IMG_SIZE = (224, 224)
BATCH_SIZE = 32  # Tăng lên một chút để Triplet Loss hiệu quả hơn
EPOCHS = 50

current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, 'processed_data')
model_path = os.path.join(current_dir, 'face_auth_model_facenet.h5')
history_path = os.path.join(current_dir, 'history.pkl')


# ================= LOAD DATA =================
def load_data(data_dir):
    images, labels, mssv_list = [], [], []
    for label, mssv in enumerate(os.listdir(data_dir)):
        mssv_dir = os.path.join(data_dir, mssv)
        if os.path.isdir(mssv_dir):
            mssv_list.append(mssv)
            for filename in os.listdir(mssv_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    path = os.path.join(mssv_dir, filename)
                    img = load_img(path, target_size=IMG_SIZE)
                    img = img_to_array(img) / 255.0
                    images.append(img)
                    labels.append(label)
    return np.array(images), np.array(labels), mssv_list


logging.info("Đang load dữ liệu...")
images, labels, mssv_list = load_data(data_dir)

# Split trước khi sort để đảm bảo Val set khách quan
train_idx = int(0.8 * len(images))
images, labels = shuffle(images, labels, random_state=42)

train_images, val_images = images[:train_idx], images[train_idx:]
train_labels, val_labels = labels[:train_idx], labels[train_idx:]

# Sắp xếp lại train để hỗ trợ việc tạo batch có Positive pairs
s_idx = np.argsort(train_labels)
train_images, train_labels = train_images[s_idx], train_labels[s_idx]


# ================= MODEL =================
def create_model():
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation=None)(x)  # Trích xuất đặc trưng
    output = layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1))(x)  # Chuẩn hóa L2 quan trọng nhất

    return models.Model(inputs=base.input, outputs=output)


model = create_model()


# ================= TRIPLET LOSS (ROBUST) =================
def triplet_loss(y_true, y_pred, margin=0.2):
    labels = tf.cast(y_true, tf.int32)
    # Tính khoảng cách an toàn chống NaN
    dot_product = tf.matmul(y_pred, tf.transpose(y_pred))
    square_norm = tf.reduce_sum(tf.square(y_pred), axis=1, keepdims=True)
    distances = tf.maximum(square_norm - 2.0 * dot_product + tf.transpose(square_norm), 1e-16)
    pdist = tf.sqrt(distances)

    mask_pos = tf.cast(tf.equal(tf.expand_dims(labels, 1), tf.expand_dims(labels, 0)), tf.float32)

    hardest_pos = tf.reduce_max(mask_pos * pdist, axis=1)
    hardest_neg = tf.reduce_min(pdist + mask_pos * 1e6, axis=1)

    return tf.reduce_mean(tf.maximum(hardest_pos - hardest_neg + margin, 0.0))


# ================= COMPILE & TRAIN =================
# Dùng lr thấp (1e-5) để ổn định giai đoạn đầu
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss=triplet_loss)

datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2]
)

# Callback
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4)
]

logging.info("Bắt đầu train...")
history = model.fit(
    datagen.flow(train_images, train_labels, batch_size=BATCH_SIZE, shuffle=False),  # shuffle=False để giữ cụm label
    validation_data=(val_images, val_labels),
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save(model_path)
logging.info(f"Đã lưu model tại {model_path}")