import torch
import json
from tqdm import tqdm
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import List, Dict, Any
import glob

class JsonVectorDataset(Dataset):
    def __init__(self, json_path: str):
        print(f"Loading data from JSON: {json_path}...")
        list_path = glob.glob(json_path + "/*.json")
        self.data = []
        for json_path in list_path:
            with open(json_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            
            for item in tqdm(raw_data, desc="Processing JSON"):
                # 1. Anchor (Câu hỏi)
                # Shape: (Hidden_Dim,)
                anc_qwen = torch.tensor(item["question_embedding_qwen3"], dtype=torch.float32)
                anc_ai = torch.tensor(item["question_embedding_aiteamvn"], dtype=torch.float32)
                
                # 2. Positive (Câu đúng)
                # Shape: (Hidden_Dim,)
                pos_qwen = torch.tensor(item["embedding_positive_qwen3"], dtype=torch.float32)
                pos_ai = torch.tensor(item["embedding_positive_aiteamvn"], dtype=torch.float32)

                # 3. Negatives (List câu sai)
                # Shape: (K_Negs, Hidden_Dim)
                negs_qwen = torch.tensor(item["list_embedding_negative_qwen3"], dtype=torch.float32)
                negs_ai = torch.tensor(item["list_embedding_negative_aiteamvn"], dtype=torch.float32)

                self.data.append({
                    "anc_qwen": anc_qwen, "anc_ai": anc_ai,
                    "pos_qwen": pos_qwen, "pos_ai": pos_ai,
                    "negs_qwen": negs_qwen, "negs_ai": negs_ai
                })
                
            del raw_data # Giải phóng RAM

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

@dataclass
class FusionCollator:
    max_negatives: int = 32 # Giới hạn số lượng negative để tránh OOM nếu list quá dài

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch_anc_qwen = []
        batch_anc_ai = []
        batch_cands_qwen = [] # Sẽ chứa [Positive, Neg1, Neg2...]
        batch_cands_ai = []

        for f in features:
            # --- Anchor ---
            batch_anc_qwen.append(f["anc_qwen"])
            batch_anc_ai.append(f["anc_ai"])

            # --- Xử lý Qwen Candidates ---
            # Ghép Positive (1, H) và Negatives (K, H) -> (1+K, H)
            pos_qwen = f["pos_qwen"].unsqueeze(0) # (1, H)
            negs_qwen = f["negs_qwen"][:self.max_negatives] # Cắt bớt nếu quá dài
            cands_qwen = torch.cat([pos_qwen, negs_qwen], dim=0) # Index 0 luôn là Positive
            batch_cands_qwen.append(cands_qwen)

            # --- Xử lý AITeam Candidates ---
            pos_ai = f["pos_ai"].unsqueeze(0)
            negs_ai = f["negs_ai"][:self.max_negatives]
            cands_ai = torch.cat([pos_ai, negs_ai], dim=0)
            batch_cands_ai.append(cands_ai)

        return {
            "anchor_qwen": torch.stack(batch_anc_qwen), # (Batch, H)
            "anchor_ai": torch.stack(batch_anc_ai),     # (Batch, H)
            
            # Lưu ý: Nếu số lượng negative mỗi mẫu KHÔNG đều nhau, 
            # lệnh torch.stack sẽ lỗi.
            # Ở đây tôi giả định dữ liệu đã sạch (luôn đủ 32 negs). 
            # Nếu không, cần pad thêm hoặc cắt bằng nhau.
            "cands_qwen": torch.stack(batch_cands_qwen), # (Batch, 1+K, H)
            "cands_ai": torch.stack(batch_cands_ai),     # (Batch, 1+K, H)
        }

class TripletDataset(Dataset):
    def __init__(self, json_path: str):
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        # Chiến thuật: Mỗi epoch random chọn 1 negative từ list negatives
        # Điều này giúp model học được đa dạng mẫu âm hơn qua các epoch
        # neg_text = random.choice(item['negatives']) if item['negatives'] else ""
        neg_text = item['negatives']
        return {
            "anchor": item['question'],
            "positive": item['positive'],
            "negative": neg_text[:min(len(item['negatives']), 32)]
        }

@dataclass
class TextCollator:
    """
    Collator này sẽ gom batch lại thành List[str] để phù hợp với 
    input của AttentionFusionModel.forward()
    """
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = {
            "anchor": [f["anchor"] for f in features],
            "positive": [f["positive"] for f in features],
            "negative": [f["negative"] for f in features]
        }
        return batch

@dataclass
class HardNegativeCollator:
    max_negatives: int = 32  # Cố định số lượng negative

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch_negatives = []
        for f in features:
            negs = f["negative"]
            # Nếu ít hơn K -> Lặp lại cho đủ
            if len(negs) < self.max_negatives:
                negs = negs * (self.max_negatives // len(negs) + 1)
            # Cắt lấy đúng K
            batch_negatives.append(negs[:self.max_negatives])

        return {
            "anchor": [f["anchor"] for f in features],
            "positive": [f["positive"] for f in features],
            "negative": batch_negatives # List[List[str]] (Batch, 32)
        }