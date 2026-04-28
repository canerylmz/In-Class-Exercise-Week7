import os
os.environ["TORCH_HOME"] = "."

import torch
from cog import BasePredictor, Input, Path
from PIL import Image
from torchvision import models


WEIGHTS = models.ResNet50_Weights.IMAGENET1K_V1


class Predictor(BasePredictor):
    def setup(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.resnet50(weights=WEIGHTS).to(self.device)
        self.model.eval()
        self.categories = WEIGHTS.meta["categories"]

    def predict(self, image: Path = Input(description="Upload a cat image")) -> dict:
        img = Image.open(image).convert("RGB")

        transform = WEIGHTS.transforms()
        input_tensor = transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            preds = self.model(input_tensor)
            probs = preds[0].softmax(0)

        cat_classes = [
            "tabby",
            "tiger cat",
            "Persian cat",
            "Siamese cat",
            "Egyptian cat",
        ]

        results = {}

        for cat in cat_classes:
            idx = self.categories.index(cat)
            results[cat] = float(probs[idx])

        best_cat = max(results, key=results.get)

        return {
            "predicted_cat_kind": best_cat,
            "confidence": results[best_cat],
            "all_cat_scores": results,
        }
