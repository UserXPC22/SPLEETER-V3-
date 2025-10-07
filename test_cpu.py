import os
import tensorflow as tf
import time
import numpy as np

# Force CPU usage for faster and more reliable training
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Disable GPU
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # Reduce TensorFlow logging

# Optimize CPU threads for better performance
tf.config.threading.set_inter_op_parallelism_threads(4)
tf.config.threading.set_intra_op_parallelism_threads(4)

print("="*60)
print("CPU-BASED TENSORFLOW CONFIGURATION")
print("="*60)

print(f"TensorFlow version: {tf.__version__}")
print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")
print(f"Available devices: {tf.config.list_physical_devices()}")
print(f"CPU devices: {tf.config.list_physical_devices('CPU')}")

# Test CPU performance
print("\n" + "="*40)
print("CPU PERFORMANCE TEST")
print("="*40)

# Create a simple neural network for testing
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(100,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Generate test data
X = np.random.random((1000, 100))
y = np.random.randint(2, size=(1000, 1))

print(f"Model architecture: {model.summary()}")

# Test training speed
print("\nTesting training speed...")
start_time = time.time()

history = model.fit(X, y, epochs=5, batch_size=32, verbose=1)

end_time = time.time()
training_time = end_time - start_time

print(f"\n✅ Training completed in {training_time:.2f} seconds")
print(f"Average time per epoch: {training_time/5:.2f} seconds")

# Test inference speed
print("\nTesting inference speed...")
start_time = time.time()

predictions = model.predict(X[:100])
end_time = time.time()
inference_time = end_time - start_time

print(f"✅ Inference completed in {inference_time:.4f} seconds")
print(f"Time per sample: {inference_time/100:.6f} seconds")

print("\n" + "="*60)
print("✅ CPU-BASED TENSORFLOW IS READY FOR TRAINING!")
print("="*60) 