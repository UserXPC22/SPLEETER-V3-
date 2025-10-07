import os
import json
import tensorflow as tf
from tensorflow_estimator.python.estimator.estimator import Estimator
from tensorflow_estimator.python.estimator.run_config import RunConfig
from spleeter.model import model_fn

# Disable eager mode for tf.compat.v1.placeholder
tf.compat.v1.disable_eager_execution()


def export_model(config_path, output_path):
    # Reset graph to avoid polluted signatures across exports
    tf.compat.v1.reset_default_graph()
    # Load config
    print(f"🔍 Looking for config at: {config_path}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"❌ Config file not found at {config_path}")
    with open(config_path) as f:
        params = json.load(f)
    print("✅ Config file found.")

    # Default to 'mix' if missing
    if "mix_name" not in params:
        print("⚠️  'mix_name' not found in config, setting default to 'mix'")
        params["mix_name"] = "mix"


    
    print("🛠 Final params being passed to estimator:")
    print(json.dumps(params, indent=2))

    # Estimator setup
    run_config = RunConfig(save_checkpoints_steps=5000)
    estimator = Estimator(
        model_fn=model_fn,
        params=params,
        config=run_config,
    )

    # Serving input receiver - predict mode expects only audio_id and waveform
    def serving_input_receiver_fn():
        receiver_tensors = {
            "audio_id": tf.compat.v1.placeholder(
                dtype=tf.string,
                shape=[None],
                name="audio_id"
            ),
            "waveform": tf.compat.v1.placeholder(
                dtype=tf.float32,
                shape=[None, params["n_channels"]],
                name="waveform"
            )
        }
        return tf.estimator.export.ServingInputReceiver(receiver_tensors, receiver_tensors)

    # Automatically detect latest checkpoint
    checkpoint_prefix = tf.train.latest_checkpoint(params["model_dir"])
    if checkpoint_prefix is None:
        raise ValueError(f"❌ No checkpoint found in {params['model_dir']}")
    print(f"✅ Using checkpoint: {checkpoint_prefix}")

    # Export model
    estimator.export_saved_model(
        output_path,
        serving_input_receiver_fn,
        checkpoint_path=checkpoint_prefix
    )
    print(f"🎉 Model exported to {output_path}")


if __name__ == "__main__":
    # Paths
    config_path = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\spleeter\spleeter_custom_config.json"
    output_path = r"C:\Xavier Paul (School Works)\Computer Science\3rd year\THESIS\exported_model"

    export_model(config_path, output_path)
