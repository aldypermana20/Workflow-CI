import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import mlflow
import mlflow.tensorflow

# Data untuk demonstrasi di Github Actions
def load_or_generate_data():
    dataset_dir = 'processed_dataset'
    if os.path.exists(dataset_dir) and os.path.exists(os.path.join(dataset_dir, 'X_train.npy')):
        print("Membaca dataset nyata...")
        X_train = np.load(os.path.join(dataset_dir, 'X_train.npy'))
        y_train = np.load(os.path.join(dataset_dir, 'y_train.npy'))
    else:
        print("Dataset nyata tidak ditemukan (CI/CD mode). Membuat dataset dummy untuk uji coba Actions...")
        X_train = np.random.rand(100, 128, 128, 3).astype('float32')
        y_train = np.random.randint(0, 3, 100)
    return X_train, y_train

def main():
    X_train, y_train = load_or_generate_data()
    
    # Model sangat sederhana agar cepat di Actions
    model = Sequential([
        Conv2D(8, (3, 3), activation='relu', input_shape=(128, 128, 3)),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(16, activation='relu'),
        Dense(3, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    mlflow.set_experiment("CI_CD_Training")
    mlflow.tensorflow.autolog()
    
    with mlflow.start_run():
        print("Training model di CI/CD...")
        model.fit(X_train, y_train, epochs=2, batch_size=32)
        
        # Simpan artifact untuk di-upload oleh GitHub Actions
        model.save("best_model.keras")
        print("Model berhasil disimpan sebagai best_model.keras")

if __name__ == "__main__":
    main()
