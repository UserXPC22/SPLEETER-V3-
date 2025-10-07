import tensorflow as tf
import argparse

def inspect_model(model_dir):
    print(f"🔍 Inspecting model at: {model_dir}")
    loaded = tf.saved_model.load(model_dir)
    infer = loaded.signatures["serving_default"]
    print("\n📄 Input signature:")
    for name, tensor in infer.structured_input_signature[1].items():
        print(f" - {name}: shape={tensor.shape}, dtype={tensor.dtype}")

    print("\n📄 Output signature:")
    for name, tensor in infer.structured_outputs.items():
        print(f" - {name}: shape={tensor.shape}, dtype={tensor.dtype}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    args = parser.parse_args()
    inspect_model(args.model_dir)
