"""
inference.py — Antigravity Face Verification
Utility for model inference, embedding extraction, and face similarity computation.
"""

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from pathlib import Path

from . import config as cfg
from .model import EmbeddingNet


class FaceInference:
    def __init__(self, checkpoint_path: str | Path, device: str = None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[inference] Loading model to {self.device}...")
        self.model = EmbeddingNet(pretrained=False).to(self.device)

        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )
        state_dict = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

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
    def get_embedding(self, image_path: str | Path | Image.Image) -> torch.Tensor:
        """
        Process an image and return its unit-norm embedding.
        """
        if isinstance(image_path, (str, Path)):
            img = Image.open(image_path).convert("RGB")
        else:
            img = image_path

        img_tensor = self.transform(img).to(self.device)
        if img_tensor.ndim == 3:
            img_tensor = img_tensor.unsqueeze(0)
        embedding = self.model.embed(img_tensor)
        return embedding

    def compare(self, img1_path: str | Path, img2_path: str | Path):
        """
        Compare two images and return the Euclidean distance and similarity score.
        """
        emb1 = self.get_embedding(img1_path)
        emb2 = self.get_embedding(img2_path)

        # Euclidean distance
        dist = torch.cdist(emb1, emb2).item()

        # Cosine similarity (same as dot product for unit vectors)
        sim = F.cosine_similarity(emb1, emb2).item()

        is_same = dist < cfg.EVAL_THRESHOLD

        return {
            "distance": dist,
            "similarity": sim,
            "is_same": is_same,
            "threshold": cfg.EVAL_THRESHOLD,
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
    print("Running inference test...")

    # Quick test
    import sys

    ckpt = Path(__file__).parent.parent / "best.pt"
    if not Path(ckpt).exists():
        print(f"Error: {ckpt} not found.")
        sys.exit(1)

    engine = FaceInference(ckpt)

    # Try demo images if they exist
    anchor = Path("faces\HD1.jpg")
    pos = Path("faces\HD2.jpg")
    neg = Path("faces\kv1.jpg")

    if anchor.exists() and pos.exists():
        res = engine.compare(anchor, pos)
        print(res)
        print(f"Anchor vs Positive: Dist={res['distance']:.4f}, Match={res['is_same']}")

    if anchor.exists() and neg.exists():
        res = engine.compare(anchor, neg)
        print(res)
        print(f"Anchor vs Negative: Dist={res['distance']:.4f}, Match={res['is_same']}")
