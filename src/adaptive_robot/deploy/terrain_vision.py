"""Frozen DINOv2-small terrain classifier (train/infer). No fabricated accuracy.

DINOv2-small (`facebook/dinov2-small`, CLS embedding ~384-d) is used ONLY as a
frozen feature extractor; a tiny logistic-regression head is trained on your
own labelled BeetleBot ground images. It is NOT pretrained to identify your
terrain classes. Dependencies (torch, transformers, sklearn, joblib, pillow)
are imported lazily so core tests don't need them.

Split by recording session/location, not random neighbouring frames, to avoid
leakage. Report macro-F1, confusion matrix, unseen-location accuracy and Pi 5
latency yourself; no number is claimed here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

DEFAULT_MODEL_ID = "facebook/dinov2-small"
DEFAULT_EMBED_DIM = 384
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
ARTIFACT_FILES = ("classifier.joblib", "labels.json", "config.json", "report.json")


def _require(module: str):
    from importlib import import_module
    try:
        return import_module(module)
    except ImportError as exc:
        raise RuntimeError(
            f"terrain_vision needs {module}; install torch transformers scikit-learn joblib pillow. "
            "Core tests intentionally do not require these."
        ) from exc


def _load_encoder(model_id: str = DEFAULT_MODEL_ID):
    torch = _require("torch")
    transformers = _require("transformers")
    processor = transformers.AutoImageProcessor.from_pretrained(model_id)
    model = transformers.AutoModel.from_pretrained(model_id)
    model.eval()
    return torch, processor, model


def embed_images(paths: Sequence[Path], *, model_id: str = DEFAULT_MODEL_ID,
                 batch_size: int = 16) -> np.ndarray:
    """Extract CLS embeddings with frozen DINOv2. Returns (N, feature_dim)."""

    torch, processor, model = _load_encoder(model_id)
    features: List[np.ndarray] = []
    paths = list(paths)
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            images = []
            from PIL import Image
            for p in batch:
                with Image.open(p) as im:
                    images.append(im.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt")
            outputs = model(**inputs)
            cls = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy()
            features.append(cls)
    if not features:
        return np.zeros((0, DEFAULT_EMBED_DIM), dtype=np.float32)
    return np.concatenate(features, axis=0).astype(np.float32)


def _collect_split(root: Path, split: str) -> Tuple[List[Path], List[str]]:
    folder = root / split
    if not folder.is_dir():
        raise ValueError(f"missing split directory: {folder}")
    paths: List[Path] = []
    labels: List[str] = []
    for label_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        for p in sorted(label_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                paths.append(p); labels.append(label_dir.name)
    if not paths:
        raise ValueError(f"no images found under {folder}")
    return paths, labels


def train_terrain_classifier(dataset_dir, out_dir, *, model_id: str = DEFAULT_MODEL_ID,
                             batch_size: int = 16) -> Dict[str, object]:
    """Train logistic head on frozen DINO embeddings; save full provenance.

    Expects `dataset_dir/{train,test}/<label>/*.jpg`. Split should already be by
    session/location. Returns report dict; does NOT claim any accuracy target.
    """

    root = Path(dataset_dir)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    train_paths, y_train = _collect_split(root, "train")
    test_paths, y_test = _collect_split(root, "test")
    X_train = embed_images(train_paths, model_id=model_id, batch_size=batch_size)
    X_test = embed_images(test_paths, model_id=model_id, batch_size=batch_size)

    sklearn = _require("sklearn.linear_model")
    metrics = _require("sklearn.metrics")
    joblib = _require("joblib")
    clf = sklearn.LogisticRegression(max_iter=2000)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    report = metrics.classification_report(y_test, pred, output_dict=True, zero_division=0)
    labels = sorted(set(y_train) | set(y_test))

    joblib.dump(clf, out / "classifier.joblib")
    (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({
        "model_id": model_id, "feature_dim": int(X_train.shape[1]),
        "n_train": len(y_train), "n_test": len(y_test), "labels": labels,
        "split": "train/test by session/location (user-provided)",
        "note": "frozen backbone; logistic head; no claimed accuracy; not real-robot validated",
    }, indent=2), encoding="utf-8")
    (out / "report.json").write_text(json.dumps({
        "classification_report": report,
        "confusion_matrix": metrics.confusion_matrix(y_test, pred, labels=labels).tolist(),
        "labels": labels,
    }, indent=2), encoding="utf-8")
    return {"report": report, "labels": labels, "out": str(out)}


class TerrainClassifier:
    """Load saved artifacts and classify one image into terrain probabilities."""

    def __init__(self, artifacts_dir, *, model_id: str = DEFAULT_MODEL_ID):
        root = Path(artifacts_dir)
        for name in ARTIFACT_FILES:
            if not (root / name).exists():
                raise FileNotFoundError(f"missing terrain artifact: {root / name}")
        joblib = _require("joblib")
        self.clf = joblib.load(root / "classifier.joblib")
        self.labels: List[str] = json.loads((root / "labels.json").read_text(encoding="utf-8"))
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.model_id = str(cfg.get("model_id", model_id))
        self.feature_dim = int(cfg.get("feature_dim", DEFAULT_EMBED_DIM))
        self._torch, self._processor, self._model = _load_encoder(self.model_id)

    def predict_proba(self, image) -> Dict[str, float]:
        torch = self._torch
        from PIL import Image
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                image = im.convert("RGB")
        elif not isinstance(image, Image.Image):
            raise TypeError("image must be a path or PIL.Image")
        with torch.inference_mode():
            inputs = self._processor(images=[image], return_tensors="pt")
            cls = self._model(**inputs).last_hidden_state[:, 0, :].detach().cpu().numpy()
        proba = np.asarray(self.clf.predict_proba(cls), dtype=float).reshape(-1)
        return {str(label): float(p) for label, p in zip(self.labels, proba)}

    def top(self, image) -> Tuple[str, float, Dict[str, float]]:
        proba = self.predict_proba(image)
        label = max(sorted(proba), key=lambda k: proba[k])
        return label, float(proba[label]), proba
