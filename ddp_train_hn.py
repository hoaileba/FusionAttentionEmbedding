
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from transformers import Trainer, TrainingArguments
from transformers import get_cosine_schedule_with_warmup
from torch.utils.data import Dataset
import json
import math
from dataclasses import dataclass
import os

from safetensors.torch import load_file
from model import AttentionFusionModel

class HardNegativeDataset(Dataset):
    def __init__(self, json_path):
        print(f"Loading dataset from: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        print(f"Loaded {len(self.data)} samples.")
            
    def __len__(self): 
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Xử lý Hard Negative
        negs = item.get('negatives', [])
        if isinstance(negs, list) and len(negs) > 0:
            hard_neg = random.choice(negs)
        elif isinstance(negs, str):
            hard_neg = negs
        else:
            hard_neg = item['positive'] # Fallback
        
        # Ép kiểu str để tránh lỗi tokenization
        return {
            "id": item.get('id', idx),
            "question": str(item['question']),
            "positive": str(item['positive']),
            "negative": str(hard_neg)
        }

@dataclass
class HardNegativeCollator:
    def __call__(self, features):
        # print(features)
        return {
            "ids": [f["id"] for f in features],
            "questions": [f["question"] for f in features],
            "positives": [f["positive"] for f in features],
            "negatives": [f["negative"] for f in features]
        }

class HardNegativeMNRLoss(nn.Module):
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(
        self, 
        query: torch.Tensor,     # (B, H)
        positive: torch.Tensor,  # (B, H)
        negative: torch.Tensor   # (B, H)
    ) -> torch.Tensor:
        
        # 1. Normalize
        query = F.normalize(query, p=2, dim=1)
        positive = F.normalize(positive, p=2, dim=1)
        negative = F.normalize(negative, p=2, dim=1)

        # 2. Tạo Candidate Pool: Nối Positive và Negative
        # Shape: (2 * B, H)
        # B hàng đầu là Positive, B hàng sau là Hard Negative
        candidates = torch.cat([positive, negative], dim=0)

        # 3. Tính Similarity Matrix
        # (B, H) x (2B, H)^T -> (B, 2B)
        scores = torch.matmul(query, candidates.T)
        scores = scores / self.temperature

        # 4. Labels
        # Vì Positive nằm ở nửa đầu của candidates, nên label của query[i] chính là i
        labels = torch.arange(query.size(0), device=query.device, dtype=torch.long)

        # 5. Calculate Loss
        # Hàm CrossEntropy sẽ tự động:
        # - Đẩy score tại vị trí label (Positive) lên cao
        # - Đè score tại các vị trí khác (In-batch Negatives + Hard Negatives) xuống thấp
        return self.cross_entropy(scores, labels)

# ... (Các import và class AdvancedAttentionFusionModel giữ nguyên từ câu trả lời trước) ...

class HardNegativeTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Dùng Loss mới xử lý được Hard Negative
        self.loss_fct = HardNegativeMNRLoss(temperature=0.05)
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        questions = inputs['questions']
        positives = inputs['positives']
        negatives = inputs['negatives'] # Có thêm field này
        
        # Encode 3 luồng
        query_emb = model(questions)
        pos_emb = model(positives)
        neg_emb = model(negatives)
        
        # Tính Loss
        loss = self.loss_fct(query_emb, pos_emb, neg_emb)
        
        if return_outputs:
            return loss, {"query": query_emb, "positive": pos_emb, "negative": neg_emb}
        return loss

def main_hn():
    # 1. Load Backbone
    qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True)
    aiteam = SentenceTransformer("AITeamVN/Vietnamese_Embedding", trust_remote_code=True)

    # 2. Khởi tạo lại kiến trúc model (phải giống hệt Round 1)
    model = AttentionFusionModel(qwen, aiteam)
    
    # 3. QUAN TRỌNG: Load weight từ Round 1
    # Giả sử bạn đã lưu model round 1 ở file .pth
    round1_path = "./self_attention_v2_1024_vlsp_zalo_bkai_mnr/checkpoint-930"
    safetensors_path = os.path.join(round1_path, "model.safetensors")
    if os.path.exists(round1_path):
        print(f"Loading checkpoint from Round 1: {round1_path}")
        # load_state_dict strict=False vì backbone đã có sẵn, chỉ load phần fusion layer
        # state_dict = load_file(round1_path)
        # model.load_state_dict(state_dict, strict=False) 
        state_dict = load_file(safetensors_path, device="cpu")
        model.load_state_dict(state_dict, strict=False) 
    else:
        print("WARNING: Không tìm thấy checkpoint Round 1. Đang train từ đầu (Không khuyến khích).")

    # 4. Dataset Hard Negative
    # File này phải chứa field 'negatives': []
    dataset = HardNegativeDataset("../dataset/text_cache/train_processed_positive_and_negative.json")
    
    # 5. Training Arguments
    # Lưu ý: Batch size có thể phải giảm một chút vì giờ ta encode thêm 1 luồng Negative nữa (tốn thêm VRAM)
    training_args = TrainingArguments(
        output_dir="./self_attention_v2_1024_vlsp_zalo_bkai_mnr_hn",
        num_train_epochs=5,              # Train ít epoch hơn Round 1 (tinh chỉnh)
        per_device_train_batch_size=128, # Giảm batch nếu OOM (vì giờ forward 3 lần: Q, P, N)
        learning_rate=5e-5,              # LR nhỏ hơn Round 1 để tránh phá vỡ weight đã học
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,  # Giữ lại tất cả columns (id, question, positive, negative)
        report_to="tensorboard",
        dataloader_num_workers=8
    )
    
    trainer = HardNegativeTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=HardNegativeCollator()
    )
    
    print("Bắt đầu train Round 2 với Hard Negatives...")
    trainer.train()
    
    # if training_args.local_rank == 0 or training_args.local_rank == -1:
    #     torch.save(model.state_dict(), "./ddp_fusion_round2_hard_negative/model_final_sota.pth")
    
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main_hn()

# if __name__ == "__main__":
#     dataset = HardNegativeDataset("../dataset/text_cache/train_processed_positive_and_negative.json")
#     # print(dataset[0])
#     # test data collator
    # collator = HardNegativeCollator()
    # batch = collator([dataset[0], dataset[1], dataset[2]])
    # print(batch)