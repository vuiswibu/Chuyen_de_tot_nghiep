import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import logging
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.utils import shuffle

# ================= CONFIG =================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50

P = 4
K = 8

current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, 'dataset')
model_path = os.path.join(current_dir, 'face_auth_model_facenet.h5')


# ================= LOAD DATA =================
def load_data(data_dir):
    images, labels = [], []

    for label, mssv in enumerate(sorted(os.listdir(data_dir))):
        mssv_dir = os.path.join(data_dir, mssv)
        if os.path.isdir(mssv_dir):
            for filename in os.listdir(mssv_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    path = os.path.join(mssv_dir, filename)
                    img = load_img(path, target_size=IMG_SIZE)
                    img = img_to_array(img) / 255.0
                    images.append(img)
                    labels.append(label)

    return np.array(images), np.array(labels)


logging.info("Đang load dữ liệu...")
images, labels = load_data(data_dir)

images, labels = shuffle(images, labels, random_state=42)

# ================= GROUP DATA =================
def group_by_label(images, labels):
    data = {}
    for img, label in zip(images, labels):
        if label not in data:
            data[label] = []
        data[label].append(img)
    return data

grouped_data = group_by_label(images, labels)
all_labels = list(grouped_data.keys())


# ================= CUSTOM GENERATOR =================
def triplet_generator():
    while True:
        batch_images = []
        batch_labels = []

        selected_labels = np.random.choice(all_labels, size=P)

        for label in selected_labels:
            imgs = grouped_data[label]

            if len(imgs) < K:
                chosen = np.random.choice(len(imgs), size=K, replace=True)
            else:
                chosen = np.random.choice(len(imgs), size=K, replace=False)

            for idx in chosen:
                batch_images.append(imgs[idx])
                batch_labels.append(label)

        yield np.array(batch_images), np.array(batch_labels)


# ================= MODEL =================
def create_model():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )

    # 🔥 Unfreeze 1 phần
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128)(x)
    output = layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1))(x)

    return models.Model(inputs=base.input, outputs=output)


model = create_model()


# ================= TRIPLET LOSS =================
def triplet_loss(y_true, y_pred, margin=0.3):  # 🔥 tăng margin
    labels = tf.cast(y_true, tf.int32)

    dot_product = tf.matmul(y_pred, tf.transpose(y_pred))
    square_norm = tf.reduce_sum(tf.square(y_pred), axis=1, keepdims=True)
    distances = tf.maximum(square_norm - 2.0 * dot_product + tf.transpose(square_norm), 1e-16)
    pdist = tf.sqrt(distances)

    mask_pos = tf.cast(tf.equal(tf.expand_dims(labels, 1), tf.expand_dims(labels, 0)), tf.float32)

    hardest_pos = tf.reduce_max(mask_pos * pdist, axis=1)
    hardest_neg = tf.reduce_min(pdist + mask_pos * 1e6, axis=1)

    return tf.reduce_mean(tf.maximum(hardest_pos - hardest_neg + margin, 0.0))


# ================= TRAIN =================
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss=triplet_loss
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='loss', patience=10, restore_best_weights=True),
]

logging.info("Bắt đầu train...")
history = model.fit(
    triplet_generator(),
    steps_per_epoch=50,
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save(model_path)
logging.info(f"Đã lưu model tại {model_path}")