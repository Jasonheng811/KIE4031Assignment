from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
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
        description="Run webcam-based waste classification with a trained model."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the trained Keras model file.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Optional metadata.json file produced by train_nasnet.py.",
    )
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--camera-index", type=int, default=0)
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

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        resized = cv2.resize(frame, (img_size, img_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        input_tensor = rgb
        input_tensor = np.expand_dims(input_tensor, axis=0)

        probabilities = model.predict(input_tensor, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_label = class_names[predicted_index]
        confidence = float(probabilities[predicted_index])

        cv2.putText(
            frame,
            f"{predicted_label} ({confidence:.2f})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Waste Classification Demo", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
