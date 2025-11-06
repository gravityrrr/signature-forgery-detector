# hybrid_signature_model.py
# Run with: pip install tensorflow==2.10 opencv-python tqdm scikit-learn
import os, random, math, cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, backend as K
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

IMG_SIZE = (150, 220)
EMBED_DIM = 128
BATCH_SIZE = 32
EPOCHS = 25
DATA_ROOT = "dataset"  # dataset/<signer_id>/genuine/*.png and /forged/*.png

# ----------------------------
# 1️⃣ Data loading utilities
# ----------------------------
def load_images_and_labels(data_root):
    images, labels = [], []
    for signer in os.listdir(data_root):
        signer_path = os.path.join(data_root, signer)
        if not os.path.isdir(signer_path): continue
        for cls, label in [('genuine', 1), ('forged', 0)]:
            cls_path = os.path.join(signer_path, cls)
            if not os.path.isdir(cls_path): continue
            for f in os.listdir(cls_path):
                if f.lower().endswith(('.png','.jpg','.jpeg')):
                    images.append(os.path.join(cls_path, f))
                    labels.append(label)
    return np.array(images), np.array(labels)

def preprocess(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE[1], IMG_SIZE[0]))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, -1)
    return img

# ----------------------------
# 2️⃣ CNN backbone
# ----------------------------
def build_base_cnn(input_shape=(150,220,1), embed_dim=EMBED_DIM):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32,3,activation='relu',padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Conv2D(64,3,activation='relu',padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Conv2D(128,3,activation='relu',padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(512,activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(embed_dim)(x)
    out = layers.Lambda(lambda t: K.l2_normalize(t, axis=1))(out)
    return Model(inp, out, name="base_cnn")

base_cnn = build_base_cnn()

# ----------------------------
# 3️⃣ Siamese Head
# ----------------------------
def euclidean_distance(vects):
    x, y = vects
    sum_square = K.sum(K.square(x - y), axis=1, keepdims=True)
    return K.sqrt(K.maximum(sum_square, K.epsilon()))

input_a = layers.Input(shape=(150,220,1))
input_b = layers.Input(shape=(150,220,1))
feat_a = base_cnn(input_a)
feat_b = base_cnn(input_b)
dist = layers.Lambda(euclidean_distance)([feat_a, feat_b])
siamese = Model([input_a, input_b], dist)
siamese.compile(optimizer='adam', loss=lambda y_true,y_pred: K.mean(y_true*K.square(y_pred)+(1-y_true)*K.square(K.maximum(1-y_pred,0))))

# ----------------------------
# 4️⃣ Classifier Head
# ----------------------------
x = base_cnn.output
y = layers.Dense(256, activation='relu')(x)
y = layers.Dropout(0.5)(y)
y = layers.Dense(1, activation='sigmoid')(y)
classifier = Model(base_cnn.input, y, name="classifier_head")
classifier.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ----------------------------
# 5️⃣ Training setup
# ----------------------------
# Load data for classifier
images, labels = load_images_and_labels(DATA_ROOT)
train_paths, val_paths, train_labels, val_labels = train_test_split(images, labels, test_size=0.2, stratify=labels)

def data_generator(paths, labels, batch_size=32):
    while True:
        idxs = np.random.permutation(len(paths))
        for i in range(0, len(paths), batch_size):
            batch_idxs = idxs[i:i+batch_size]
            imgs = np.array([preprocess(paths[j]) for j in batch_idxs])
            lbls = np.array([labels[j] for j in batch_idxs])
            yield imgs, lbls

train_gen = data_generator(train_paths, train_labels, BATCH_SIZE)
val_gen = data_generator(val_paths, val_labels, BATCH_SIZE)

# Train classifier first to give CNN a good feature space
print("\n🧩 Training classifier head (genuine vs forged)...")
classifier.fit(train_gen, steps_per_epoch=len(train_paths)//BATCH_SIZE, validation_data=val_gen, validation_steps=len(val_paths)//BATCH_SIZE, epochs=EPOCHS)

# Optionally train siamese head on pairs afterward (similar to previous model)

# ----------------------------
# 6️⃣ Save both models
# ----------------------------
base_cnn.save("signature_feature_extractor.h5")
classifier.save("signature_classifier.h5")
siamese.save("signature_siamese.h5")
print("✅ Saved hybrid models successfully.")
