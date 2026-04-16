from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from data_utils import (
    CANONICAL_CLASSES,
    DEFAULT_MANIFEST_CSV,
    DEFAULT_MANIFEST_JSON,
    PREPARED_MANIFEST_DIR,
    REALWASTE_LABEL_MAPPING,
    REALWASTE_LOCAL_DIR,
    TRASHNET_LOCAL_DIR,
    compute_average_hash,
    compute_sha256,
    ensure_local_copy,
    has_realwaste_structure,
    has_trashnet_structure,
    list_image_files,
    resolve_realwaste_dir,
    resolve_trashnet_dir,
)

REALWASTE_ARCHIVE_URL = "https://github.com/sam-single/realwaste/archive/refs/heads/main.zip"


@dataclass
class ImageRecord:
    filepath: Path
    label: str
    source: str
    split: str
    source_label: str


@dataclass
class DuplicateRecord:
    filepath: str
    label: str
    source: str
    split: str
    reason: str
    matched_filepath: str | None = None
    matched_split: str | None = None
    matched_source: str | None = None


class BKTreeNode:
    def __init__(self, item_index: int, hash_value: int) -> None:
        self.item_index = item_index
        self.hash_value = hash_value
        self.children: dict[int, BKTreeNode] = {}


class BKTree:
    def __init__(self) -> None:
        self.root: BKTreeNode | None = None

    @staticmethod
    def _distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, item_index: int, hash_value: int) -> None:
        if self.root is None:
            self.root = BKTreeNode(item_index, hash_value)
            return

        node = self.root
        while True:
            distance = self._distance(hash_value, node.hash_value)
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = BKTreeNode(item_index, hash_value)
                return
            node = child

    def search(self, hash_value: int, max_distance: int) -> list[int]:
        if self.root is None:
            return []

        matches: list[int] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = self._distance(hash_value, node.hash_value)
            if distance <= max_distance:
                matches.append(node.item_index)

            lower_bound = distance - max_distance
            upper_bound = distance + max_distance
            for child_distance, child in node.children.items():
                if lower_bound <= child_distance <= upper_bound:
                    stack.append(child)

        return matches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a merged waste-classification manifest with a frozen TrashNet "
            "test split and mapped RealWaste train/validation data."
        )
    )
    parser.add_argument("--trashnet-dir", type=Path, default=None)
    parser.add_argument("--realwaste-dir", type=Path, default=None)
    parser.add_argument("--download-trashnet", action="store_true")
    parser.add_argument("--download-realwaste", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PREPARED_MANIFEST_DIR,
        help="Directory used for the merged manifest and audit artifacts.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=4,
        help="Maximum Hamming distance used for cross-split near-duplicate removal.",
    )
    return parser.parse_args()


def download_realwaste(target_dir: Path) -> Path:
    if has_realwaste_structure(target_dir):
        return target_dir

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="realwaste_download_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        archive_path = temp_dir / "realwaste_main.zip"
        print(f"Downloading RealWaste archive from {REALWASTE_ARCHIVE_URL}")
        urllib.request.urlretrieve(REALWASTE_ARCHIVE_URL, archive_path)

        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(temp_dir)

        extracted_dirs = list(temp_dir.glob("realwaste-*/RealWaste"))
        if not extracted_dirs:
            raise FileNotFoundError(
                "Could not locate the RealWaste directory inside the downloaded archive."
            )

        source_dir = extracted_dirs[0]
        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

    if not has_realwaste_structure(target_dir):
        raise FileNotFoundError(
            f"Downloaded RealWaste content does not contain the expected folders: {target_dir}"
        )
    return target_dir


def assign_split(
    paths: np.ndarray,
    labels: np.ndarray,
    seed: int,
    train_split: float,
    val_split: float,
    test_split: float,
) -> dict[str, set[str]]:
    if not np.isclose(train_split + val_split + test_split, 1.0):
        raise ValueError("Split fractions must sum to 1.")

    indices = np.arange(len(paths))
    train_indices, holdout_indices = train_test_split(
        indices,
        test_size=val_split + test_split,
        stratify=labels,
        random_state=seed,
    )

    if test_split == 0:
        val_indices = holdout_indices
        test_indices = np.array([], dtype=int)
    else:
        relative_test = test_split / (val_split + test_split)
        val_indices, test_indices = train_test_split(
            holdout_indices,
            test_size=relative_test,
            stratify=labels[holdout_indices],
            random_state=seed,
        )

    return {
        "train": {str(paths[index]) for index in train_indices},
        "val": {str(paths[index]) for index in val_indices},
        "test": {str(paths[index]) for index in test_indices},
    }


def collect_trashnet_records(
    trashnet_dir: Path,
    seed: int,
    val_split: float,
    test_split: float,
) -> list[ImageRecord]:
    paths: list[str] = []
    labels: list[str] = []

    for label in CANONICAL_CLASSES:
        for file_path in list_image_files(trashnet_dir / label):
            paths.append(str(file_path.resolve()))
            labels.append(label)

    split_map = assign_split(
        paths=np.array(paths),
        labels=np.array(labels),
        seed=seed,
        train_split=1.0 - val_split - test_split,
        val_split=val_split,
        test_split=test_split,
    )

    records: list[ImageRecord] = []
    for file_path, label in zip(paths, labels):
        split = next(name for name, members in split_map.items() if file_path in members)
        records.append(
            ImageRecord(
                filepath=Path(file_path),
                label=label,
                source="trashnet",
                split=split,
                source_label=label,
            )
        )
    return records


def collect_realwaste_records(
    realwaste_dir: Path,
    seed: int,
    val_split: float,
    test_split: float,
) -> list[ImageRecord]:
    paths: list[str] = []
    labels: list[str] = []
    source_labels: list[str] = []

    for source_label, mapped_label in REALWASTE_LABEL_MAPPING.items():
        for file_path in list_image_files(realwaste_dir / source_label):
            paths.append(str(file_path.resolve()))
            labels.append(mapped_label)
            source_labels.append(source_label)

    relative_val_split = val_split / (1.0 - test_split)
    train_paths, val_paths, train_labels, val_labels, train_source, val_source = train_test_split(
        np.array(paths),
        np.array(labels),
        np.array(source_labels),
        test_size=relative_val_split,
        stratify=np.array(labels),
        random_state=seed,
    )

    records: list[ImageRecord] = []
    for file_path, label, source_label in zip(train_paths, train_labels, train_source):
        records.append(
            ImageRecord(
                filepath=Path(file_path),
                label=str(label),
                source="realwaste",
                split="train",
                source_label=str(source_label),
            )
        )
    for file_path, label, source_label in zip(val_paths, val_labels, val_source):
        records.append(
            ImageRecord(
                filepath=Path(file_path),
                label=str(label),
                source="realwaste",
                split="val",
                source_label=str(source_label),
            )
        )
    return records


def deduplicate_records(
    records: list[ImageRecord],
    phash_threshold: int,
) -> tuple[list[ImageRecord], list[DuplicateRecord]]:
    split_priority = {"test": 0, "val": 1, "train": 2}
    source_priority = {"trashnet": 0, "realwaste": 1}

    retained: list[ImageRecord] = []
    retained_hashes: list[int] = []
    hash_to_record_index: dict[str, int] = {}
    duplicate_records: list[DuplicateRecord] = []
    tree = BKTree()

    ordered_records = sorted(
        records,
        key=lambda record: (
            split_priority[record.split],
            source_priority[record.source],
            record.label,
            str(record.filepath),
        ),
    )

    for record in ordered_records:
        sha256 = compute_sha256(record.filepath)
        if sha256 in hash_to_record_index:
            matched = retained[hash_to_record_index[sha256]]
            duplicate_records.append(
                DuplicateRecord(
                    filepath=str(record.filepath),
                    label=record.label,
                    source=record.source,
                    split=record.split,
                    reason="exact_sha256_duplicate",
                    matched_filepath=str(matched.filepath),
                    matched_split=matched.split,
                    matched_source=matched.source,
                )
            )
            continue

        phash = compute_average_hash(record.filepath)
        match_index = None
        for retained_index in tree.search(phash, phash_threshold):
            retained_record = retained[retained_index]
            if retained_record.split != record.split:
                match_index = retained_index
                break

        if match_index is not None:
            matched = retained[match_index]
            duplicate_records.append(
                DuplicateRecord(
                    filepath=str(record.filepath),
                    label=record.label,
                    source=record.source,
                    split=record.split,
                    reason="cross_split_perceptual_duplicate",
                    matched_filepath=str(matched.filepath),
                    matched_split=matched.split,
                    matched_source=matched.source,
                )
            )
            continue

        hash_to_record_index[sha256] = len(retained)
        retained_hashes.append(phash)
        retained.append(record)
        tree.add(len(retained) - 1, phash)

    return retained, duplicate_records


def validate_records(records: list[ImageRecord]) -> None:
    split_to_labels: dict[str, set[str]] = defaultdict(set)
    split_to_sources: dict[str, set[str]] = defaultdict(set)
    for record in records:
        split_to_labels[record.split].add(record.label)
        split_to_sources[record.split].add(record.source)

    for split in ("train", "val", "test"):
        if split_to_labels[split] != set(CANONICAL_CLASSES):
            raise ValueError(
                f"Split `{split}` does not contain all six classes: {split_to_labels[split]}"
            )

    if split_to_sources["test"] != {"trashnet"}:
        raise ValueError("The frozen test split must contain only TrashNet samples.")


def build_summary(records: list[ImageRecord]) -> dict[str, object]:
    counts_by_split = Counter(record.split for record in records)
    counts_by_label_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    counts_by_source_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for record in records:
        counts_by_label_split[record.split][record.label] += 1
        counts_by_source_split[record.split][record.source] += 1

    return {
        "total_samples": len(records),
        "counts_by_split": dict(counts_by_split),
        "counts_by_label_split": {
            split: dict(sorted(counts.items()))
            for split, counts in counts_by_label_split.items()
        },
        "counts_by_source_split": {
            split: dict(sorted(counts.items()))
            for split, counts in counts_by_source_split.items()
        },
    }


def write_manifest(records: list[ImageRecord], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = output_dir / DEFAULT_MANIFEST_CSV.name
    manifest_json = output_dir / DEFAULT_MANIFEST_JSON.name

    ordered = sorted(
        records,
        key=lambda record: (record.split, record.label, record.source, str(record.filepath)),
    )

    with manifest_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filepath", "label", "source", "split"])
        writer.writeheader()
        for record in ordered:
            writer.writerow(
                {
                    "filepath": str(record.filepath),
                    "label": record.label,
                    "source": record.source,
                    "split": record.split,
                }
            )

    manifest_payload = [
        {
            "filepath": str(record.filepath),
            "label": record.label,
            "source": record.source,
            "split": record.split,
        }
        for record in ordered
    ]
    manifest_json.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return manifest_csv, manifest_json


def main() -> None:
    args = parse_args()

    trashnet_dir = resolve_trashnet_dir(args.trashnet_dir, args.download_trashnet)
    trashnet_dir = ensure_local_copy(trashnet_dir, TRASHNET_LOCAL_DIR, has_trashnet_structure)

    if args.download_realwaste:
        realwaste_dir = download_realwaste(REALWASTE_LOCAL_DIR.resolve())
    else:
        resolved_realwaste = resolve_realwaste_dir(args.realwaste_dir)
        realwaste_dir = ensure_local_copy(
            resolved_realwaste,
            REALWASTE_LOCAL_DIR,
            has_realwaste_structure,
        )

    records = collect_trashnet_records(
        trashnet_dir=trashnet_dir,
        seed=args.seed,
        val_split=args.val_split,
        test_split=args.test_split,
    )
    records.extend(
        collect_realwaste_records(
            realwaste_dir=realwaste_dir,
            seed=args.seed,
            val_split=args.val_split,
            test_split=args.test_split,
        )
    )

    retained_records, duplicate_records = deduplicate_records(
        records=records,
        phash_threshold=args.phash_threshold,
    )
    validate_records(retained_records)

    output_dir = args.output_dir.resolve()
    manifest_csv, manifest_json = write_manifest(retained_records, output_dir)
    summary = build_summary(retained_records)

    summary_payload = {
        "trashnet_dir": str(trashnet_dir.resolve()),
        "realwaste_dir": str(realwaste_dir.resolve()),
        "seed": args.seed,
        "val_split": args.val_split,
        "test_split": args.test_split,
        "phash_threshold": args.phash_threshold,
        "duplicates_removed": len(duplicate_records),
        "summary": summary,
    }

    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    (output_dir / "duplicate_report.json").write_text(
        json.dumps([duplicate.__dict__ for duplicate in duplicate_records], indent=2),
        encoding="utf-8",
    )

    print(f"Manifest CSV: {manifest_csv}")
    print(f"Manifest JSON: {manifest_json}")
    print(f"Total samples kept: {summary['total_samples']}")
    print(f"Duplicates removed: {len(duplicate_records)}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
