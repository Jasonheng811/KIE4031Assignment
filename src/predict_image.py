from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the waste class for a single image."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the trained Keras model file.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the image to classify.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Optional metadata.json file produced by train_nasnet.py.",
    )
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def load_metadata(model_path: Path, explicit_metadata: Path | None) -> dict[str, object]:
    metadata_path = explicit_metadata or model_path.parent / "metadata.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    args = parse_args()

    import tensorflow as tf

    model = tf.keras.models.load_model(args.model, compile=False)
    metadata = load_metadata(args.model, args.metadata)
    class_names = metadata.get("class_names", DEFAULT_CLASS_NAMES)
    img_size = args.img_size or metadata.get("img_size", 224)

    image = tf.keras.utils.load_img(args.image, target_size=(img_size, img_size))
    image_array = tf.keras.utils.img_to_array(image).astype(np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1][: args.top_k]

    print(f"Image: {args.image}")
    print(f"Predicted class: {class_names[int(np.argmax(probabilities))]}")
    print("Top probabilities:")
    for index in top_indices:
        print(f"  {class_names[int(index)]}: {probabilities[int(index)]:.4f}")


if __name__ == "__main__":
    main()
