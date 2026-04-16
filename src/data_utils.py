from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

CANONICAL_CLASSES = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
)

IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")

TRASHNET_LOCAL_DIR = Path("data/dataset-resized")
REALWASTE_LOCAL_DIR = Path("data/external/realwaste/RealWaste")
PREPARED_MANIFEST_DIR = Path("data/prepared/manifests")
DEFAULT_MANIFEST_CSV = PREPARED_MANIFEST_DIR / "merged_manifest.csv"
DEFAULT_MANIFEST_JSON = PREPARED_MANIFEST_DIR / "merged_manifest.json"

REALWASTE_LABEL_MAPPING = {
    "Cardboard": "cardboard",
    "Glass": "glass",
    "Metal": "metal",
    "Paper": "paper",
    "Plastic": "plastic",
    "Miscellaneous Trash": "trash",
}

REALWASTE_EXPECTED_DIRS = tuple(REALWASTE_LABEL_MAPPING.keys())


def has_class_structure(path: Path, expected_classes: tuple[str, ...]) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    child_dirs = {child.name for child in path.iterdir() if child.is_dir()}
    return set(expected_classes).issubset(child_dirs)


def has_trashnet_structure(path: Path) -> bool:
    return has_class_structure(path, CANONICAL_CLASSES)


def has_realwaste_structure(path: Path) -> bool:
    return has_class_structure(path, REALWASTE_EXPECTED_DIRS)


def find_dataset_dir(path: Path, expected_classes: tuple[str, ...]) -> Path | None:
    candidates = [path]
    if path.exists() and path.is_dir():
        candidates.extend(child for child in path.iterdir() if child.is_dir())

    for candidate in candidates:
        if has_class_structure(candidate, expected_classes):
            return candidate

    for candidate in candidates:
        if not candidate.exists() or not candidate.is_dir():
            continue
        for child in candidate.rglob("*"):
            if child.is_dir() and has_class_structure(child, expected_classes):
                return child

    return None


def list_image_files(directory: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in IMAGE_EXTENSIONS:
        files.extend(directory.glob(pattern))
    return sorted(files)


def resolve_trashnet_dir(dataset_dir: Path | None, should_download: bool) -> Path:
    if dataset_dir is not None:
        resolved = find_dataset_dir(dataset_dir, CANONICAL_CLASSES)
        if resolved is None:
            raise FileNotFoundError(
                f"Could not find TrashNet class folders under: {dataset_dir}"
            )
        return resolved

    fallback_paths = [
        TRASHNET_LOCAL_DIR,
        Path("data"),
        Path("dataset-resized"),
    ]

    kagglehub_cache_root = (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "feyzazkefe"
        / "trashnet"
    )
    if kagglehub_cache_root.exists():
        fallback_paths.append(kagglehub_cache_root)

    for path in fallback_paths:
        resolved = find_dataset_dir(path, CANONICAL_CLASSES)
        if resolved is not None:
            return resolved

    if should_download:
        try:
            import kagglehub
        except ImportError as exc:
            raise RuntimeError(
                "kagglehub is not installed. Run `pip install -r requirements.txt` "
                "or download TrashNet manually."
            ) from exc

        downloaded_root = Path(
            kagglehub.dataset_download("feyzazkefe/trashnet")
        ).resolve()
        resolved = find_dataset_dir(downloaded_root, CANONICAL_CLASSES)
        if resolved is None:
            raise FileNotFoundError(
                f"TrashNet was downloaded to {downloaded_root}, but the class folders "
                "could not be located automatically."
            )
        return resolved

    raise FileNotFoundError(
        "TrashNet not found. Use --trashnet-dir or rerun with --download-trashnet."
    )


def resolve_realwaste_dir(realwaste_dir: Path | None) -> Path:
    candidates = [REALWASTE_LOCAL_DIR, REALWASTE_LOCAL_DIR.parent]
    if realwaste_dir is not None:
        candidates.insert(0, realwaste_dir)

    for path in candidates:
        resolved = find_dataset_dir(path, REALWASTE_EXPECTED_DIRS)
        if resolved is not None:
            return resolved

    raise FileNotFoundError(
        "RealWaste not found. Provide --realwaste-dir or use --download-realwaste."
    )


def ensure_local_copy(
    dataset_dir: Path,
    local_dataset_dir: Path,
    validator,
) -> Path:
    dataset_dir = dataset_dir.resolve()
    local_dataset_dir = local_dataset_dir.resolve()

    if validator(local_dataset_dir):
        return local_dataset_dir

    if dataset_dir == local_dataset_dir:
        return dataset_dir

    local_dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(dataset_dir, local_dataset_dir, dirs_exist_ok=True)
    return local_dataset_dir


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_average_hash(file_path: Path, hash_size: int = 8) -> int:
    resampling = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    with Image.open(file_path) as image:
        grayscale = image.convert("L").resize((hash_size, hash_size), resampling)
        pixels = np.asarray(grayscale, dtype=np.float32)
    mean_value = pixels.mean()
    bits = 0
    for value in pixels.flatten():
        bits = (bits << 1) | int(value >= mean_value)
    return bits


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()
