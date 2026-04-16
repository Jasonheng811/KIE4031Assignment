from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

from data_utils import CANONICAL_CLASSES, DEFAULT_MANIFEST_CSV

BACKBONE_CHOICES = ("nasnetmobile", "efficientnetb0", "efficientnetb3")
DEFAULT_IMAGE_SIZES = {
    "nasnetmobile": 224,
    "efficientnetb0": 224,
    "efficientnetb3": 300,
}
DEFAULT_BATCH_SIZES = {
    "nasnetmobile": 32,
    "efficientnetb0": 32,
    "efficientnetb3": 16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a waste classifier from a prepared manifest using NASNetMobile "
            "or EfficientNet transfer learning."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_CSV,
        help="CSV manifest created by src/prepare_dataset.py.",
    )
    parser.add_argument(
        "--backbone",
        choices=BACKBONE_CHOICES,
        default="efficientnetb3",
        help="Pretrained backbone used for transfer learning.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory used to store the trained model and evaluation artifacts.",
    )
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--stage2-epochs", type=int, default=20)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--top-unfreeze-fraction",
        type=float,
        default=0.4,
        help="Fraction of backbone layers unfrozen during stage 2.",
    )
    parser.add_argument(
        "--stage1-learning-rate",
        type=float,
        default=1e-3,
    )
    parser.add_argument(
        "--stage2-learning-rate",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--use-focal-loss",
        dest="use_focal_loss",
        action="store_true",
        help="Use focal loss during both training stages.",
    )
    parser.add_argument(
        "--no-focal-loss",
        dest="use_focal_loss",
        action="store_false",
        help="Use standard categorical cross-entropy instead of focal loss.",
    )
    parser.set_defaults(use_focal_loss=True)
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the frozen test split after training. Use this only for the final chosen run.",
    )
    return parser.parse_args()


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run `python src/prepare_dataset.py` first."
        )

    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required_columns = {"filepath", "label", "source", "split"}
        if not required_columns.issubset(reader.fieldnames or set()):
            raise ValueError(
                f"Manifest must contain columns {sorted(required_columns)}, got {reader.fieldnames}"
            )

        rows = []
        for row in reader:
            filepath = Path(row["filepath"]).resolve()
            if row["label"] not in CANONICAL_CLASSES:
                raise ValueError(f"Unexpected label in manifest: {row['label']}")
            if row["split"] not in {"train", "val", "test"}:
                raise ValueError(f"Unexpected split in manifest: {row['split']}")
            rows.append(
                {
                    "filepath": str(filepath),
                    "label": row["label"],
                    "source": row["source"],
                    "split": row["split"],
                }
            )
    return rows


def summarize_manifest(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        summary[row["split"]][row["label"]] += 1
    return {split: dict(sorted(counts.items())) for split, counts in summary.items()}


def split_manifest_rows(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    split_rows = {"train": [], "val": [], "test": []}
    for row in rows:
        split_rows[row["split"]].append(row)
    for split, split_values in split_rows.items():
        labels = {row["label"] for row in split_values}
        if labels != set(CANONICAL_CLASSES):
            raise ValueError(f"Split `{split}` does not contain all six classes: {labels}")
    return split_rows


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir.resolve()
    return Path("outputs") / args.backbone


def resolve_image_size(args: argparse.Namespace) -> int:
    if args.img_size is not None:
        return args.img_size
    return DEFAULT_IMAGE_SIZES[args.backbone]


def resolve_batch_size(args: argparse.Namespace) -> int:
    if args.batch_size is not None:
        return args.batch_size
    return DEFAULT_BATCH_SIZES[args.backbone]


def rows_to_arrays(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    label_to_index = {label: index for index, label in enumerate(CANONICAL_CLASSES)}
    filepaths = np.array([row["filepath"] for row in rows], dtype=np.str_)
    labels = np.array([label_to_index[row["label"]] for row in rows], dtype=np.int32)
    sources = np.array([row["source"] for row in rows], dtype=np.str_)
    return filepaths, labels, sources


def build_tf_dataset(
    tf_module,
    filepaths: np.ndarray,
    labels: np.ndarray,
    img_size: int,
    batch_size: int,
    seed: int,
    shuffle: bool,
):
    num_classes = len(CANONICAL_CLASSES)

    def load_image(path, label):
        image = tf_module.io.read_file(path)
        image = tf_module.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf_module.image.resize(image, [img_size, img_size])
        image = tf_module.cast(image, tf_module.float32)
        one_hot = tf_module.one_hot(label, depth=num_classes)
        return image, one_hot

    dataset = tf_module.data.Dataset.from_tensor_slices((filepaths, labels))
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(filepaths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(load_image, num_parallel_calls=tf_module.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf_module.data.AUTOTUNE)
    return dataset


def resolve_backbone(tf_module, backbone_name: str, img_size: int):
    if backbone_name == "nasnetmobile":
        constructor = tf_module.keras.applications.NASNetMobile
        preprocess_input = tf_module.keras.applications.nasnet.preprocess_input
    elif backbone_name == "efficientnetb0":
        constructor = tf_module.keras.applications.EfficientNetB0
        preprocess_input = tf_module.keras.applications.efficientnet.preprocess_input
    elif backbone_name == "efficientnetb3":
        constructor = tf_module.keras.applications.EfficientNetB3
        preprocess_input = tf_module.keras.applications.efficientnet.preprocess_input
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    base_model = constructor(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )
    return base_model, preprocess_input


def build_model(tf_module, backbone_name: str, img_size: int, num_classes: int):
    base_model, preprocess_input = resolve_backbone(tf_module, backbone_name, img_size)

    augmentation = tf_module.keras.Sequential(
        [
            tf_module.keras.layers.RandomFlip("horizontal"),
            tf_module.keras.layers.RandomRotation(0.08),
            tf_module.keras.layers.RandomZoom(0.12),
            tf_module.keras.layers.RandomTranslation(0.1, 0.1),
            tf_module.keras.layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )

    inputs = tf_module.keras.Input(shape=(img_size, img_size, 3), name="image")
    x = augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = tf_module.keras.layers.GlobalAveragePooling2D()(x)
    x = tf_module.keras.layers.Dropout(0.4)(x)
    outputs = tf_module.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="classifier",
    )(x)

    model = tf_module.keras.Model(inputs, outputs, name=f"{backbone_name}_waste_classifier")
    return model, base_model


def set_backbone_trainable(tf_module, base_model, unfreeze_fraction: float, freeze_all: bool) -> None:
    if freeze_all:
        for layer in base_model.layers:
            layer.trainable = False
        return

    cutoff = int(len(base_model.layers) * (1.0 - unfreeze_fraction))
    for index, layer in enumerate(base_model.layers):
        layer.trainable = index >= cutoff
        if isinstance(layer, tf_module.keras.layers.BatchNormalization):
            layer.trainable = False


def build_loss(tf_module, use_focal_loss: bool, label_smoothing: float):
    if use_focal_loss:
        if hasattr(tf_module.keras.losses, "CategoricalFocalCrossentropy"):
            return tf_module.keras.losses.CategoricalFocalCrossentropy(
                gamma=2.0,
                label_smoothing=label_smoothing,
            )

        class SerializableCategoricalFocalLoss(tf_module.keras.losses.Loss):
            def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0):
                super().__init__(name="categorical_focal_loss")
                self.gamma = gamma
                self.label_smoothing = label_smoothing

            def call(self, y_true, y_pred):  # noqa: ANN001
                y_true = tf_module.cast(y_true, tf_module.float32)
                y_pred = tf_module.cast(y_pred, tf_module.float32)
                if self.label_smoothing > 0:
                    num_classes = tf_module.cast(
                        tf_module.shape(y_true)[-1], tf_module.float32
                    )
                    y_true = y_true * (1.0 - self.label_smoothing) + (
                        self.label_smoothing / num_classes
                    )

                epsilon = tf_module.keras.backend.epsilon()
                y_pred = tf_module.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
                ce = -y_true * tf_module.math.log(y_pred)
                focal = tf_module.pow(1.0 - y_pred, self.gamma) * ce
                return tf_module.reduce_sum(focal, axis=-1)

            def get_config(self) -> dict[str, float]:
                return {
                    "gamma": self.gamma,
                    "label_smoothing": self.label_smoothing,
                }

        return SerializableCategoricalFocalLoss(
            gamma=2.0,
            label_smoothing=label_smoothing,
        )
    return tf_module.keras.losses.CategoricalCrossentropy(
        label_smoothing=label_smoothing
    )


def compile_model(tf_module, model, learning_rate: float, loss) -> None:  # noqa: ANN001
    model.compile(
        optimizer=tf_module.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )


def build_class_weights(labels: np.ndarray) -> dict[int, float]:
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CANONICAL_CLASSES)),
        y=labels,
    )
    return {index: float(value) for index, value in enumerate(weights)}


def train_stage(
    tf_module,
    model,
    train_ds,
    val_ds,
    val_labels: np.ndarray,
    epochs: int,
    checkpoint_path: Path,
    class_weights: dict[int, float],
    learning_rate: float,
    loss,
):
    if epochs <= 0:
        return None

    compile_model(tf_module, model, learning_rate=learning_rate, loss=loss)

    class ValidationMetricsCallback(tf_module.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):  # noqa: ANN001
            logs = logs or {}
            predictions = self.model.predict(val_ds, verbose=0)
            predicted_labels = np.argmax(predictions, axis=1)
            macro_f1 = f1_score(
                val_labels,
                predicted_labels,
                average="macro",
                zero_division=0,
            )
            weighted_f1 = f1_score(
                val_labels,
                predicted_labels,
                average="weighted",
                zero_division=0,
            )
            logs["val_macro_f1"] = float(macro_f1)
            logs["val_weighted_f1"] = float(weighted_f1)
            print(
                f" - val_macro_f1: {macro_f1:.4f}"
                f" - val_weighted_f1: {weighted_f1:.4f}",
                end="",
            )

    validation_callback = ValidationMetricsCallback()
    checkpoint_callback = tf_module.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_macro_f1",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=[validation_callback, checkpoint_callback],
        verbose=1,
    )
    return history


def merge_histories(histories: list) -> dict[str, list[float]]:  # noqa: ANN001
    merged: dict[str, list[float]] = defaultdict(list)
    for history in histories:
        if history is None:
            continue
        for key, values in history.history.items():
            merged[key].extend(values)
    return dict(merged)


def save_training_curves(history: dict[str, list[float]], output_path: Path, stage1_epochs: int) -> None:
    plt.figure(figsize=(15, 4))

    plt.subplot(1, 3, 1)
    plt.plot(history.get("accuracy", []), label="Train Accuracy")
    plt.plot(history.get("val_accuracy", []), label="Validation Accuracy")
    plt.axvline(max(stage1_epochs - 1, 0), color="gray", linestyle="--", alpha=0.6)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(history.get("loss", []), label="Train Loss")
    plt.plot(history.get("val_loss", []), label="Validation Loss")
    plt.axvline(max(stage1_epochs - 1, 0), color="gray", linestyle="--", alpha=0.6)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(history.get("val_macro_f1", []), label="Validation Macro-F1")
    plt.plot(history.get("val_weighted_f1", []), label="Validation Weighted-F1")
    plt.axvline(max(stage1_epochs - 1, 0), color="gray", linestyle="--", alpha=0.6)
    plt.xlabel("Epoch")
    plt.ylabel("F1")
    plt.title("Validation F1")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CANONICAL_CLASSES,
        yticklabels=CANONICAL_CLASSES,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def evaluate_split(model, dataset, labels: np.ndarray) -> dict[str, object]:  # noqa: ANN001
    probabilities = model.predict(dataset, verbose=1)
    predicted_labels = np.argmax(probabilities, axis=1)
    report_text = classification_report(
        labels,
        predicted_labels,
        target_names=CANONICAL_CLASSES,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        labels,
        predicted_labels,
        target_names=CANONICAL_CLASSES,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    return {
        "probabilities": probabilities,
        "predicted_labels": predicted_labels,
        "report_text": report_text,
        "report_dict": report_dict,
    }


def save_predictions_csv(
    filepaths: np.ndarray,
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filepath", "true_label", "predicted_label", "confidence"],
        )
        writer.writeheader()
        for filepath, true_label, predicted_label, probability in zip(
            filepaths,
            true_labels,
            predicted_labels,
            probabilities,
        ):
            writer.writerow(
                {
                    "filepath": filepath,
                    "true_label": CANONICAL_CLASSES[int(true_label)],
                    "predicted_label": CANONICAL_CLASSES[int(predicted_label)],
                    "confidence": f"{float(np.max(probability)):.6f}",
                }
            )


def save_hard_examples(
    filepaths: np.ndarray,
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
    limit: int = 100,
) -> None:
    wrong_examples = []
    for filepath, true_label, predicted_label, probability in zip(
        filepaths,
        true_labels,
        predicted_labels,
        probabilities,
    ):
        confidence = float(np.max(probability))
        if int(true_label) == int(predicted_label):
            continue
        wrong_examples.append(
            {
                "filepath": filepath,
                "true_label": CANONICAL_CLASSES[int(true_label)],
                "predicted_label": CANONICAL_CLASSES[int(predicted_label)],
                "confidence": confidence,
            }
        )

    wrong_examples.sort(key=lambda item: item["confidence"], reverse=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filepath", "true_label", "predicted_label", "confidence"],
        )
        writer.writeheader()
        for row in wrong_examples[:limit]:
            writer.writerow(
                {
                    **row,
                    "confidence": f"{row['confidence']:.6f}",
                }
            )


def collect_source_counts(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        counts[row["split"]][row["source"]] += 1
    return {split: dict(sorted(values.items())) for split, values in counts.items()}


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_size = resolve_image_size(args)
    batch_size = resolve_batch_size(args)

    manifest_rows = load_manifest(args.manifest.resolve())
    split_rows = split_manifest_rows(manifest_rows)
    split_counts = summarize_manifest(manifest_rows)
    source_counts = collect_source_counts(manifest_rows)

    train_filepaths, train_labels, _ = rows_to_arrays(split_rows["train"])
    val_filepaths, val_labels, _ = rows_to_arrays(split_rows["val"])
    test_filepaths, test_labels, _ = rows_to_arrays(split_rows["test"])
    class_weights = build_class_weights(train_labels)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)

    train_ds = build_tf_dataset(
        tf_module=tf,
        filepaths=train_filepaths,
        labels=train_labels,
        img_size=img_size,
        batch_size=batch_size,
        seed=args.seed,
        shuffle=True,
    )
    val_ds = build_tf_dataset(
        tf_module=tf,
        filepaths=val_filepaths,
        labels=val_labels,
        img_size=img_size,
        batch_size=batch_size,
        seed=args.seed,
        shuffle=False,
    )
    test_ds = build_tf_dataset(
        tf_module=tf,
        filepaths=test_filepaths,
        labels=test_labels,
        img_size=img_size,
        batch_size=batch_size,
        seed=args.seed,
        shuffle=False,
    )

    model, base_model = build_model(
        tf_module=tf,
        backbone_name=args.backbone,
        img_size=img_size,
        num_classes=len(CANONICAL_CLASSES),
    )
    checkpoint_path = output_dir / "best_model.keras"
    loss = build_loss(
        tf_module=tf,
        use_focal_loss=args.use_focal_loss,
        label_smoothing=args.label_smoothing,
    )

    set_backbone_trainable(
        tf_module=tf,
        base_model=base_model,
        unfreeze_fraction=args.top_unfreeze_fraction,
        freeze_all=True,
    )
    stage1_history = train_stage(
        tf_module=tf,
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        val_labels=val_labels,
        epochs=args.stage1_epochs,
        checkpoint_path=checkpoint_path,
        class_weights=class_weights,
        learning_rate=args.stage1_learning_rate,
        loss=loss,
    )
    if args.stage1_epochs > 0 and checkpoint_path.exists():
        best_stage1_model = tf.keras.models.load_model(checkpoint_path, compile=False)
        model.set_weights(best_stage1_model.get_weights())

    set_backbone_trainable(
        tf_module=tf,
        base_model=base_model,
        unfreeze_fraction=args.top_unfreeze_fraction,
        freeze_all=False,
    )
    stage2_history = train_stage(
        tf_module=tf,
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        val_labels=val_labels,
        epochs=args.stage2_epochs,
        checkpoint_path=checkpoint_path,
        class_weights=class_weights,
        learning_rate=args.stage2_learning_rate,
        loss=loss,
    )

    merged_history = merge_histories([stage1_history, stage2_history])
    if not checkpoint_path.exists():
        raise FileNotFoundError("No best checkpoint was saved during training.")

    best_model = tf.keras.models.load_model(checkpoint_path, compile=False)
    compile_model(
        tf_module=tf,
        model=best_model,
        learning_rate=args.stage2_learning_rate,
        loss=loss,
    )

    val_metrics = evaluate_split(best_model, val_ds, val_labels)
    val_accuracy = float(np.mean(val_metrics["predicted_labels"] == val_labels))
    val_macro_f1 = float(
        val_metrics["report_dict"]["macro avg"]["f1-score"]
    )
    val_weighted_f1 = float(
        val_metrics["report_dict"]["weighted avg"]["f1-score"]
    )

    save_training_curves(
        history=merged_history,
        output_path=output_dir / "training_curves.png",
        stage1_epochs=args.stage1_epochs,
    )
    save_confusion_matrix(
        y_true=val_labels,
        y_pred=val_metrics["predicted_labels"],
        output_path=output_dir / "validation_confusion_matrix.png",
        title="Validation Confusion Matrix",
    )
    (output_dir / "validation_classification_report.txt").write_text(
        val_metrics["report_text"],
        encoding="utf-8",
    )
    save_predictions_csv(
        filepaths=val_filepaths,
        true_labels=val_labels,
        predicted_labels=val_metrics["predicted_labels"],
        probabilities=val_metrics["probabilities"],
        output_path=output_dir / "validation_predictions.csv",
    )
    save_hard_examples(
        filepaths=val_filepaths,
        true_labels=val_labels,
        predicted_labels=val_metrics["predicted_labels"],
        probabilities=val_metrics["probabilities"],
        output_path=output_dir / "validation_hard_examples.csv",
    )

    test_accuracy = None
    test_macro_f1 = None
    test_weighted_f1 = None
    stale_test_files = [
        output_dir / "test_confusion_matrix.png",
        output_dir / "test_classification_report.txt",
        output_dir / "test_predictions.csv",
    ]
    if args.evaluate_test:
        test_metrics = evaluate_split(best_model, test_ds, test_labels)
        test_accuracy = float(np.mean(test_metrics["predicted_labels"] == test_labels))
        test_macro_f1 = float(test_metrics["report_dict"]["macro avg"]["f1-score"])
        test_weighted_f1 = float(
            test_metrics["report_dict"]["weighted avg"]["f1-score"]
        )
        save_confusion_matrix(
            y_true=test_labels,
            y_pred=test_metrics["predicted_labels"],
            output_path=output_dir / "test_confusion_matrix.png",
            title="Test Confusion Matrix",
        )
        (output_dir / "test_classification_report.txt").write_text(
            test_metrics["report_text"],
            encoding="utf-8",
        )
        save_predictions_csv(
            filepaths=test_filepaths,
            true_labels=test_labels,
            predicted_labels=test_metrics["predicted_labels"],
            probabilities=test_metrics["probabilities"],
            output_path=output_dir / "test_predictions.csv",
        )
        (output_dir / "classification_report.txt").write_text(
            test_metrics["report_text"],
            encoding="utf-8",
        )
        generic_confusion_source = output_dir / "test_confusion_matrix.png"
    else:
        for stale_file in stale_test_files:
            if stale_file.exists():
                stale_file.unlink()
        (output_dir / "classification_report.txt").write_text(
            val_metrics["report_text"],
            encoding="utf-8",
        )
        generic_confusion_source = output_dir / "validation_confusion_matrix.png"

    metrics = {
        "manifest": str(args.manifest.resolve()),
        "backbone": args.backbone,
        "img_size": img_size,
        "batch_size": batch_size,
        "seed": args.seed,
        "stage1_epochs": args.stage1_epochs,
        "stage2_epochs": args.stage2_epochs,
        "stage1_learning_rate": args.stage1_learning_rate,
        "stage2_learning_rate": args.stage2_learning_rate,
        "top_unfreeze_fraction": args.top_unfreeze_fraction,
        "use_focal_loss": args.use_focal_loss,
        "label_smoothing": args.label_smoothing,
        "evaluate_test": args.evaluate_test,
        "train_samples": int(len(train_labels)),
        "validation_samples": int(len(val_labels)),
        "test_samples": int(len(test_labels)),
        "class_weights": class_weights,
        "split_counts": split_counts,
        "source_counts": source_counts,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_macro_f1,
        "validation_weighted_f1": val_weighted_f1,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "test_weighted_f1": test_weighted_f1,
        "best_validation_macro_f1": (
            float(max(merged_history.get("val_macro_f1", [val_macro_f1])))
            if merged_history.get("val_macro_f1")
            else val_macro_f1
        ),
    }

    metadata = {
        "class_names": list(CANONICAL_CLASSES),
        "img_size": img_size,
        "backbone": args.backbone,
        "model_path": str(checkpoint_path.resolve()),
    }

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (output_dir / "history.json").write_text(
        json.dumps(merged_history, indent=2),
        encoding="utf-8",
    )
    (output_dir / "class_names.json").write_text(
        json.dumps(list(CANONICAL_CLASSES), indent=2),
        encoding="utf-8",
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    (output_dir / "split_counts.json").write_text(
        json.dumps(
            {
                "split_counts": split_counts,
                "source_counts": source_counts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Backward-compatible alias for image viewers that expect a generic filename.
    if generic_confusion_source.exists():
        (output_dir / "confusion_matrix.png").write_bytes(
            generic_confusion_source.read_bytes()
        )

    print("\nTraining complete.")
    print(f"Backbone: {args.backbone}")
    print(f"Best model: {checkpoint_path}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Validation macro-F1: {val_macro_f1:.4f}")
    if args.evaluate_test and test_accuracy is not None:
        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Test macro-F1: {test_macro_f1:.4f}")
    else:
        print("Test evaluation skipped. Re-run with --evaluate-test for the final selected model.")
    print(f"Artifacts saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
