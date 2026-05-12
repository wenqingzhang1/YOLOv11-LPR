import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K, callbacks
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import datetime
import pandas as pd

# 配置中文显示
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ================================
# ✅ 1. 字符字典
# ================================
char_dict = {
    "京": 0, "沪": 1, "津": 2, "渝": 3, "冀": 4, "晋": 5, "蒙": 6, "辽": 7, "吉": 8, "黑": 9,
    "苏": 10, "浙": 11, "皖": 12, "闽": 13, "赣": 14, "鲁": 15, "豫": 16, "鄂": 17, "湘": 18,
    "粤": 19, "桂": 20, "琼": 21, "川": 22, "贵": 23, "云": 24, "藏": 25, "陕": 26, "甘": 27,
    "青": 28, "宁": 29, "新": 30,
    "0": 31, "1": 32, "2": 33, "3": 34, "4": 35, "5": 36, "6": 37, "7": 38, "8": 39, "9": 40,
    "A": 41, "B": 42, "C": 43, "D": 44, "E": 45, "F": 46, "G": 47, "H": 48, "J": 49, "K": 50,
    "L": 51, "M": 52, "N": 53, "P": 54, "Q": 55, "R": 56, "S": 57, "T": 58, "U": 59, "V": 60,
    "W": 61, "X": 62, "Y": 63, "Z": 64
}

idx2char = {v: k for k, v in char_dict.items()}
NUM_CLASSES = len(char_dict) + 1  # CTC blank

IMG_WIDTH = 240
IMG_HEIGHT = 80
MAX_LABEL_LEN = 7

# ================================
# ✅ 2. 数据读取
# ================================
def load_data(path):
    X, y, y_len = [], [], []
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path not found: {path}")

    files = sorted([f for f in os.listdir(path) if f.endswith(('.jpg', '.png', '.jpeg'))])
    n = len(files)
    print(f"Start reading {n} images from {path}...")

    for i, name in enumerate(files):
        if i % 500 == 0 and i > 0:
            print(f" {i}/{n} images read.")
        
        label_text = name[:MAX_LABEL_LEN]
        if len(label_text) != MAX_LABEL_LEN or not all(c in char_dict for c in label_text):
            continue

        try:
            img_path = os.path.join(path, name)
            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
            img = img.astype(np.float32) / 255.0

            label = [char_dict[c] for c in label_text]
            X.append(img)
            y.append(label)
            y_len.append(len(label))

        except Exception:
            continue

    print(f"Successfully loaded {len(X)} images")
    return np.array(X), y, np.array(y_len)

# ================================
# ✅ 3. CRNN 模型构建
# ================================
def build_crnn():
    input_img = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name="image")

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(input_img)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 1))(x)
    x = layers.Conv2D(512, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(512, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 1))(x)

    x = layers.Conv2D(512, (5, 1), activation="relu")(x)

    x = layers.Reshape(target_shape=(-1, 512))(x)

    x = layers.Bidirectional(
        layers.LSTM(256, return_sequences=True, kernel_initializer='he_normal')
    )(x)

    x = layers.Bidirectional(
        layers.LSTM(256, return_sequences=True, kernel_initializer='he_normal')
    )(x)

    y_pred = layers.Dense(NUM_CLASSES, activation="softmax", name="y_pred")(x)
    return input_img, y_pred

# ================================
# CTC 相关函数
# ================================
def ctc_lambda(args):
    y_pred, labels, input_len, label_len = args
    return K.ctc_batch_cost(labels, y_pred, input_len, label_len)

def plot_ctc_history(history, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('CRNN Model Loss (CTC)')
    plt.ylabel('CTC Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=150)
    plt.close()
    print("✅ 训练历史图已保存")

def decode_ctc_batch(y_pred):
    input_len = np.ones(y_pred.shape[0]) * y_pred.shape[1]
    results = K.ctc_decode(y_pred, input_length=input_len, greedy=True)[0][0]
    results = K.get_value(results)
    return results

def analyze_ctc_results(infer_model, X_val, y_val, output_dir):
    print("正在评估验证集准确率...")

    y_pred_prob = infer_model.predict(X_val, batch_size=32)
    decoded_indices = decode_ctc_batch(y_pred_prob)

    correct_count = 0
    total_count = len(X_val)
    val_logs = []

    for i in range(total_count):
        true_label_idx = y_val[i]
        true_text = "".join([idx2char[x] for x in true_label_idx])

        pred_idx_list = decoded_indices[i]
        pred_text = "".join(idx2char[idx] for idx in pred_idx_list if idx != -1 and idx < len(char_dict))

        if true_text == pred_text:
            correct_count += 1

        val_logs.append([true_text, pred_text, true_text == pred_text])

    accuracy = correct_count / total_count
    print(f"验证集准确率: {accuracy:.2%}")

    df = pd.DataFrame(val_logs, columns=['True_Label', 'Pred_Label', 'Is_Correct'])
    df.to_excel(os.path.join(output_dir, 'validation_details.xlsx'), index=False)

# ================================
# ✅ 5. 主训练函数
# ================================
def train(epochs=35, batch_size=32):
    output_dir = "training_result"
    os.makedirs(output_dir, exist_ok=True)

    path = r'D:\licensen_plate\ccpd\new_ccpd'
    X, y, y_len = load_data(path)

    X_train, X_val, y_train, y_val, len_train, len_val = train_test_split(
        X, y, y_len, test_size=0.2, random_state=42
    )

    y_train_pad = tf.keras.preprocessing.sequence.pad_sequences(
        y_train, maxlen=MAX_LABEL_LEN, padding="post"
    )
    y_val_pad = tf.keras.preprocessing.sequence.pad_sequences(
        y_val, maxlen=MAX_LABEL_LEN, padding="post"
    )

    img_in, y_pred = build_crnn()

    labels = layers.Input(name="label", shape=(MAX_LABEL_LEN,), dtype="int32")
    input_len = layers.Input(name="input_len", shape=(1,), dtype="int32")
    label_len = layers.Input(name="label_len", shape=(1,), dtype="int32")

    loss_out = layers.Lambda(ctc_lambda, name="ctc_loss")(
        [y_pred, labels, input_len, label_len]
    )

    model = models.Model(
        inputs=[img_in, labels, input_len, label_len],
        outputs=loss_out
    )
    model.compile(optimizer="adam", loss=lambda y_true, y_pred: y_pred)

    model.summary()

    time_steps = y_pred.shape[1]
    train_input_len = np.ones((len(X_train), 1)) * time_steps
    val_input_len = np.ones((len(X_val), 1)) * time_steps

    history = model.fit(
        [X_train, y_train_pad, train_input_len, len_train],
        np.zeros(len(X_train)),
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(
            [X_val, y_val_pad, val_input_len, len_val],
            np.zeros(len(X_val))
        ),
        callbacks=[
            callbacks.ModelCheckpoint(
                os.path.join(output_dir, "best_model.h5"), save_best_only=True, monitor='val_loss'
            ),
            callbacks.CSVLogger(os.path.join(output_dir, "training_log.csv")),
            callbacks.ReduceLROnPlateau(patience=3, monitor='val_loss'),
            callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        ]
    )

    infer_model = models.Model(img_in, y_pred)
    infer_model.save(os.path.join(output_dir, "final_model.h5"))
    print("✅ 推理模型已保存：final_model.h5")

    try:
        plot_ctc_history(history, output_dir)
        analyze_ctc_results(infer_model, X_val, y_val, output_dir)
    except Exception as e:
        print(f"可视化分析出错: {e}")

if __name__ == "__main__":
    train(epochs=35, batch_size=32)
