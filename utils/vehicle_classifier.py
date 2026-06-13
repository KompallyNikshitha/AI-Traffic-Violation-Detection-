import torch
import open_clip
from PIL import Image
import numpy as np
from typing import List, Tuple
import os

class VehicleClassifier:
    def __init__(self, model_name='ViT-B-32-quickgelu', pretrained='laion2b_s34b_b88k'):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval()
        self.model.to(self.device)
        self.colors = ['red', 'blue', 'green', 'yellow', 'white', 'black', 'silver', 'gray']
        self.makes = ['honda', 'toyota', 'ford', 'bmw', 'audi', 'mercedes', 'volkswagen', 'hyundai']
        self.templates = [f'a {color} {make} car' for color in self.colors for make in self.makes]
        self.templates += [f'a {color} motorcycle', f'a {color} bike', f'a {color} truck', f'a {color} van', f'a {color} suv']
        self.text_tokens = open_clip.tokenize(self.templates).to(self.device)

    def classify_vehicle(self, image_crop: Image.Image, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Classify vehicle crop: return top_k (description, similarity)
        """
        image_input = self.preprocess(image_crop).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features = self.model.encode_text(self.text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            similarities = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            top_probs, top_ids = similarities.topk(top_k, dim=-1)
        
        results = []
        for i in range(top_k):
            desc = self.templates[top_ids[0][i]]
            prob = top_probs[0][i].item()
            results.append((desc, prob))
        return results

# Global instance
classifier = None

def get_vehicle_desc(image_path: str) -> str:
    global classifier
    if classifier is None:
        classifier = VehicleClassifier()
    
    try:
        crop = Image.open(image_path).convert('RGB')
        results = classifier.classify_vehicle(crop)
        # Pick top
        top_desc = results[0][0] if results else 'unknown vehicle'
        return top_desc
    except Exception as e:
        print(f"Classification error: {e}")
        return 'unknown vehicle'

if __name__ == "__main__":
    # Test
    # desc = get_vehicle_desc("path/to/crop.jpg")
    # print(desc)
    pass

