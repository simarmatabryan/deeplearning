# ==============================
# 1. IMPORT
# ==============================
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers  import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# ==============================
# 2. CEK PATH (PENTING!)
# ==============================
base_dir = r"C:\Users\USER\OneDrive\Dokumen\deeep learning\fruits-360-original-size\fruits-360-original-size"  # Ganti dengan path dataset kamu

train_dir = os.path.join(base_dir, "Training")
test_dir = os.path.join(base_dir, "Test")
val_dir = os.path.join(base_dir, "Validation")

print("Cek folder:", os.listdir(base_dir))

# validasi
if not os.path.exists(train_dir):
    raise Exception("Folder Training tidak ditemukan!")

if not os.path.exists(test_dir):
    raise Exception("Folder Test tidak ditemukan!")

if not os.path.exists(val_dir):
    raise Exception("Folder Validation tidak ditemukan!")

print("Semua folder aman ✔️")

# ==============================
# 3. PREPROCESSING
# ==============================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(100, 100),
    batch_size=32,
    class_mode='categorical'
)

val_data = test_datagen.flow_from_directory(
    val_dir,
    target_size=(100, 100),
    batch_size=32,
    class_mode='categorical'
)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(100, 100),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

print("Jumlah kelas:", train_data.num_classes)

# ==============================
# 4. MODEL CNN
# ==============================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(train_data.num_classes, activation='softmax')
])

# ==============================
# 5. COMPILE
# ==============================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================
# 6. TRAINING
# ==============================
history = model.fit(
    train_data,
    epochs=10,
    validation_data=val_data
)

# ==============================
# 7. EVALUASI
# ==============================
loss, acc = model.evaluate(test_data)
print("Akurasi Test:", acc)

# ==============================
# 8. VISUALISASI
# ==============================
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Akurasi Training vs Validation")
plt.legend(["Train", "Validation"])
plt.show()

# ==============================
# 9. SAVE MODEL
# ==============================
model.save("model_buah.h5")
print("Model disimpan!")

# ==============================
# 10. PREDIKSI GAMBAR
# ==============================
from tensorflow.keras.preprocessing import image

def prediksi(path):
    img = image.load_img(path, target_size=(100,100))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img /= 255.0

    pred = model.predict(img)
    kelas = list(train_data.class_indices.keys())

    print("Hasil:", kelas[np.argmax(pred)])

# contoh:
# prediksi("apel.jpg")