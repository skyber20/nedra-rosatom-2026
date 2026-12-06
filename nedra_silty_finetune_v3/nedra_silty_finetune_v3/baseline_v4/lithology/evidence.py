"""Read classification embeddings and compare them with training examples."""
import hashlib
from pathlib import Path
import numpy as np

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def predict_with_features(model, images, image_size=256):
    if not images or model.task != "classify":
        raise ValueError("A nonempty image batch and classification weights are required")
    if model.predictor is None:
        model.predict(images[:1], imgsz=image_size, device="cpu", batch=32, verbose=False)
    # AutoBackend makes a fused copy. Hook that copy, not model.model.
    head = model.predictor.model.model.model[-1]
    if not hasattr(head, "linear"):
        raise ValueError("Unsupported head; tested with YOLO11n-cls")
    captured = []
    handle = head.linear.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().cpu().numpy().copy()))
    try:
        results = model.predict(images, imgsz=image_size, device="cpu", batch=32, verbose=False)
    finally:
        handle.remove()
    features = np.concatenate(captured, axis=0).astype(np.float32)
    if len(features) != len(images) or len(results) != len(images):
        raise RuntimeError("Embedding/result batch mismatch")
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    scores = np.asarray([r.probs.data.cpu().numpy() for r in results], dtype=np.float32)
    return scores, features

class ReferenceBank:
    def __init__(self, path, names):
        with np.load(path, allow_pickle=False) as data:
            self.features = data["features"].copy()
            self.labels = data["labels"].copy()
            self.paths = data["paths"].copy()
            if list(data["names"]) != list(names):
                raise ValueError("Reference-bank classes differ from the checkpoint")
        if self.features.ndim != 2 or len(self.features) != len(self.labels):
            raise ValueError("Invalid reference bank")
        self.names = list(names)

    def compare(self, features, predicted_class, k=5):
        if features.shape[1] != self.features.shape[1]:
            raise ValueError("Embedding dimensions differ")
        similarity = np.clip(features @ self.features.T, -1, 1)
        k = min(k, len(self.labels))
        nearest = np.argsort(similarity, axis=1)[:, -k:][:, ::-1]
        votes = np.asarray([np.bincount(self.labels[ids], minlength=len(self.names)) for ids in nearest])
        winners = votes.argmax(axis=1)
        fraction = votes[:, predicted_class]/k
        return dict(class_examples=int((self.labels == predicted_class).sum()),
                    votes_required=int(np.ceil(.6*k)),
                    supported=(winners == predicted_class) & (fraction >= .6),
                    distance=1-similarity[:, self.labels == predicted_class].max(axis=1),
                    nearest_paths=self.paths[nearest[:, 0]])
