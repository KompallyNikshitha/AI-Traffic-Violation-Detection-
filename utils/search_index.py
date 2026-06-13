import json
import faiss
import numpy as np
from PIL import Image
import open_clip
import torch
import os
import sys
sys.path.append('.')
from vehicle_classifier import get_vehicle_desc

BASE_PATH = os.getcwd()
JSON_PATH = os.path.join(BASE_PATH, "violations", "violations.json")
IMAGE_DIR = os.path.join(BASE_PATH, "evidence", "images")
INDEX_PATH = os.path.join(BASE_PATH, "utils", "faiss_index.bin")
METADATA_PATH = os.path.join(BASE_PATH, "utils", "index_metadata.json")

class SearchIndex:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model_name = 'ViT-B-32-quickgelu'
        pretrained = 'laion400m_e32'  # Fixed pretrained tag
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval()
        self.model.to(self.device)
        self.text_queries = ['traffic violation', 'car overspeed', 'bike signal jump', 'triple riding', 'wrong lane', 'helmet violation']

    def build(self):
        if not os.path.exists(JSON_PATH):
            print("No violations.json found")
            return
        
        with open(JSON_PATH, "r") as f:
            violations = json.load(f)
        
        embeddings = []
        metadata = []
        
        text_token = open_clip.tokenize(self.text_queries).to(self.device)
        with torch.no_grad():
            text_embeds = self.model.encode_text(text_token)
            text_embeds /= text_embeds.norm(dim=-1, keepdim=True)
        
        for i, v in enumerate(violations):
            image_path = os.path.join(IMAGE_DIR, v.get('image_path', ''))
            desc = v.get('vehicle_desc', 'unknown')
            
            # Image embed
            img_embed = None
            if os.path.exists(image_path):
                try:
                    img = Image.open(image_path).convert('RGB')
                    img_input = self.preprocess(img).unsqueeze(0).to(self.device)
                    img_embed = self.model.encode_image(img_input)
                    img_embed /= img_embed.norm(dim=-1, keepdim=True)
                except:
                    pass
            
            # Text embed (violation + desc)
            text = f"{v.get('violation_type', '')} {desc} track {v.get('track_id', '')}"
            text_token = open_clip.tokenize([text]).to(self.device)
            text_embed = self.model.encode_text(text_token)
            text_embed /= text_embed.norm(dim=-1, keepdim=True)
            
            # Combined
            if img_embed is not None:
                combined = 0.5 * img_embed.detach() + 0.5 * text_embed.detach()
                combined = combined.cpu().numpy()
            else:
                combined = text_embed.detach().cpu().numpy()
            
            embeddings.append(combined.flatten())
            metadata.append({
                'index': i,
                'violation': v
            })
        
        if not embeddings:
            print("No valid embeddings")
            return
        
        embeddings = np.array(embeddings).astype('float32')
        d = embeddings.shape[1]
        
        # FAISS index
        index = faiss.IndexFlatIP(d)  # Cosine sim
        index.add(embeddings)
        
        faiss.write_index(index, INDEX_PATH)
        with open(METADATA_PATH, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Built index: {len(metadata)} violations")

if __name__ == "__main__":
    idx = SearchIndex()
    idx.build()

