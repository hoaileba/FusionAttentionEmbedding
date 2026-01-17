from torch.utils.data import Dataset
import json
from dataclasses import dataclass

class RawTextDataset(Dataset):
    def __init__(self, json_path, batch_size=64):
        self.batch_size = batch_size
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
            
    def __len__(self): return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        negs = item['negatives']
        # Đảm bảo đủ 32 negative
        if not negs: negs = [""] * self.batch_size
        if len(negs) < self.batch_size: negs = negs * (self.batch_size // len(negs) + 1)
        return {
            "anchor": item['question'],
            "positive": item['positive'],
            "negatives": negs[:self.batch_size]
        }

@dataclass
class TextCollator:
    def __call__(self, features):
        return {
            "anchor": [f["anchor"] for f in features],
            "positive": [f["positive"] for f in features],
            "negatives": [f["negatives"] for f in features]
        }