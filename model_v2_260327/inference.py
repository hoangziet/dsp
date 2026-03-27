"""
optimize/inference.py — Optimized Face Verification
Utility for embedding extraction and face similarity computation.

Changes vs original:
  - Normalize stats: ImageNet ([0.485, 0.456, 0.406]) — consistent with training
    (original had correct stats here but training used [0.5]*3; now they match)
  - Removed debug print statements (os.path.exists, hardcoded demo paths)
  - Checkpoint path defaults to optimize/checkpoints/best.pt
  - Clean __main__ block using relative demo paths
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from . import config as cfg
from .model import EmbeddingNet


class FaceInference:
    """
    Lightweight inference engine for face embedding and comparison.

    Usage:
        engine = FaceInference("optimize/checkpoints/best.pt")
        result = engine.compare("img1.jpg", "img2.jpg")
        print(result["distance"], result["is_same"])
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = EmbeddingNet(pretrained=False).to(self.device)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()

        # [CHANGE] Use ImageNet stats — matches training transform in optimize/dataset.py
        self.transform = transforms.Compose([
            transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.NORM_MEAN, std=cfg.NORM_STD),
        ])
        
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def detect_and_crop_face(self, image: Image.Image | np.ndarray, return_bbox=False):
        """
        Phát hiện và cắt khuôn mặt từ ảnh.
        Returns: PIL Image của khuôn mặt đã cắt, hoặc None nếu không tìm thấy.
        """
        if isinstance(image, Image.Image):
            img = np.array(image.convert("RGB"))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            img = image

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        if len(faces) == 0:
            return None

        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])

        if return_bbox:
            return (x, y, w, h)

        face_roi = img[y : y + h, x : x + w]
        face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        return Image.fromarray(face_rgb)

    @torch.no_grad()
    def get_embedding(self, image: str | Path | Image.Image) -> torch.Tensor:
        """
        Return unit-norm embedding for a single image.

        Args:
            image: file path (str/Path) or PIL Image

        Returns:
            Tensor of shape (1, EMBED_DIM), unit-norm
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        tensor = self.transform(image).to(self.device)
        return self.model.embed(tensor)

    def compare(
        self,
        img1: str | Path | Image.Image,
        img2: str | Path | Image.Image,
        threshold: float | None = None,
    ) -> dict[str, float | bool]:
        """
        Compare two face images.

        Returns:
            distance   : Euclidean distance (lower = more similar)
            similarity : cosine similarity (higher = more similar, same as dot
                         product for unit-norm vectors)
            is_same    : True if distance < threshold
            threshold  : threshold used
        """
        emb1 = self.get_embedding(img1)
        emb2 = self.get_embedding(img2)

        dist = torch.cdist(emb1, emb2).item()
        sim  = F.cosine_similarity(emb1, emb2).item()

        thr = threshold if threshold is not None else cfg.EVAL_THRESHOLD

        return {
            "distance":   dist,
            "similarity": sim,
            "is_same":    dist < thr,
            "threshold":  thr,
        }
        
    def compare_embeddings(self, emb1: torch.Tensor, emb2: torch.Tensor):
        """
        Compare two embeddings and return the Euclidean distance and similarity score.
        """
        dist = torch.cdist(emb1, emb2).item()
        sim = F.cosine_similarity(emb1, emb2).item()
        is_same = dist < cfg.EVAL_THRESHOLD

        return {
            "distance": dist,
            "similarity": sim,
            "is_same": is_same,
            "threshold": cfg.EVAL_THRESHOLD,
        }



if __name__ == "__main__":
    ckpt = Path(__file__).parent / "checkpoints" / "best.pt"
    if not ckpt.exists():
        print(f"[inference] No checkpoint at {ckpt}. Run train.py first.")
        sys.exit(1)

    engine = FaceInference(ckpt)

    demo_dir = Path(__file__).parent.parent / "demo"
    imgs = sorted(demo_dir.glob("*.png"))

    if len(imgs) >= 2:
        res = engine.compare(imgs[0], imgs[1])
        print(f"  {imgs[0].name}  vs  {imgs[1].name}")
        print(f"  Distance   : {res['distance']:.4f}")
        print(f"  Similarity : {res['similarity']:.4f}")
        print(f"  Same person: {res['is_same']}")
    else:
        print("[inference] Place at least 2 .png files in the demo/ folder to test.")
