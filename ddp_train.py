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
from model import AttentionFusionModel

class MNRLoss(nn.Module):
    """
    Multiple Negatives Ranking Loss (In-Batch Negatives)
    
    Sử dụng các positive của sample khác trong batch làm negative.
    Có hỗ trợ mask để loại bỏ các sample có cùng id hoặc cùng text.
    
    Công thức: L = -log( exp(sim(q_i, p_i)/τ) / Σ_j exp(sim(q_i, p_j)/τ) )
    
    Args:
        temperature: Temperature scaling (τ). Giá trị nhỏ → phân phối sharp hơn
    """
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature

    def forward(
        self, 
        query: torch.Tensor,           # (B, H) - question embeddings
        positive: torch.Tensor,        # (B, H) - positive embeddings
        ids: List[int] = None,         # List[B] - sample ids để mask
        positive_texts: List[str] = None  # List[B] - positive texts để mask duplicates
    ) -> torch.Tensor:
        """
        Tính MNR Loss với in-batch negatives và masking
        
        Args:
            query: Question embeddings, shape (B, H)
            positive: Positive document embeddings, shape (B, H)
            ids: Sample IDs - samples với cùng id sẽ không bị coi là negative
            positive_texts: Positive texts - samples với cùng text sẽ không bị coi là negative
            
        Returns:
            Scalar loss value
        """
        B = query.size(0)
        device = query.device
        
        # 1. L2 Normalize
        query = F.normalize(query, p=2, dim=1)       # (B, H)
        positive = F.normalize(positive, p=2, dim=1) # (B, H)
        
        # 2. Tính similarity matrix: (B, B)
        # sim[i][j] = cosine_similarity(query_i, positive_j)
        sim_matrix = torch.matmul(query, positive.T)  # (B, B)
        
        # 3. Scale by temperature
        sim_matrix = sim_matrix / self.temperature
        
        # 4. Tạo mask để loại bỏ invalid negatives
        # mask[i][j] = True nếu j KHÔNG phải là valid negative cho i
        mask = torch.zeros(B, B, dtype=torch.bool, device=device)
        
        # 4.1 Mask diagonal (positive của chính nó - không mask vì đây là target)
        # Diagonal sẽ là label, không cần mask
        
        # 4.2 Mask samples có cùng id
        if ids is not None:
            for i in range(B):
                for j in range(B):
                    if i != j and ids[i] == ids[j]:
                        mask[i][j] = True
        
        # 4.3 Mask samples có cùng positive text
        if positive_texts is not None:
            for i in range(B):
                for j in range(B):
                    if i != j and positive_texts[i] == positive_texts[j]:
                        mask[i][j] = True
        
        # 5. Apply mask: set masked positions to large negative value
        # Điều này sẽ làm softmax gần như bỏ qua các vị trí này
        sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))
        
        # 6. Labels = diagonal indices (positive của sample i nằm ở vị trí i)
        labels = torch.arange(B, dtype=torch.long, device=device)
        
        # 7. Cross entropy loss
        loss = F.cross_entropy(sim_matrix, labels)
        
        return loss


class InfoNCELoss(nn.Module):
    """
    InfoNCE Loss cho Contrastive Learning (với explicit negatives)
    
    Công thức: L = -log( exp(sim(q, p+)/τ) / Σ exp(sim(q, pi)/τ) )
    """
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(
        self, 
        query: torch.Tensor,      # (B, H) - question embeddings
        positive: torch.Tensor,   # (B, H) - positive embeddings  
        negatives: torch.Tensor   # (B, K, H) - K negative embeddings per sample
    ) -> torch.Tensor:
        # 1. L2 Normalize
        query = F.normalize(query, p=2, dim=1)
        positive = F.normalize(positive, p=2, dim=1)
        negatives = F.normalize(negatives, p=2, dim=2)
        
        # 2. Tính cosine similarity với positive
        sim_positive = torch.sum(query * positive, dim=1, keepdim=True)
        
        # 3. Tính cosine similarity với negatives
        sim_negatives = torch.bmm(
            query.unsqueeze(1),
            negatives.transpose(1, 2)
        ).squeeze(1)
        
        # 4. Ghép logits
        logits = torch.cat([sim_positive, sim_negatives], dim=1)
        logits = logits / self.temperature
        
        # 5. Labels = 0
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        
        return self.cross_entropy(logits, labels)

# --- 3. DATASET & COLLATOR ---
class PositiveOnlyDataset(Dataset):
    """
    Dataset cho training với in-batch negatives (MNR Loss).
    Chỉ cần question và positive, negative được lấy từ batch.
    """
    def __init__(self, json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
            
    def __len__(self): 
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            "id": item['id'],
            "question": item['question'],
            "positive": item['positive']
        }

@dataclass
class PositiveOnlyCollator:
    """Collator cho PositiveOnlyDataset"""
    def __call__(self, features):
        return {
            "ids": [f["id"] for f in features],
            "questions": [f["question"] for f in features],
            "positives": [f["positive"] for f in features]
        }

# --- 4. TRAINER CHO DDP ---
class DDPTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # MNR Loss với in-batch negatives
        self.mnr_loss = MNRLoss(temperature=0.05)
    def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
        """
        Sử dụng Cosine Schedule with Warmup.
        Đây là chuẩn vàng cho training Transformer/Embedding models.
        """
        if self.lr_scheduler is None:
            self.lr_scheduler = get_cosine_schedule_with_warmup(
                self.optimizer if optimizer is None else optimizer,
                num_warmup_steps=int(num_training_steps * 0.1), # 10% steps đầu để warmup
                num_training_steps=num_training_steps
            )
        return self.lr_scheduler

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute MNR Loss với in-batch negatives.
        
        Samples có cùng id hoặc cùng positive text sẽ KHÔNG bị coi là negative.
        
        Input format:
            - ids: List[int] - B sample ids
            - questions: List[str] - B questions  
            - positives: List[str] - B positive documents
        """
        ids = inputs['ids']
        questions = inputs['questions']
        positives = inputs['positives']
        
        # 1. Encode question embeddings: (B, H)
        query_emb = model(questions)
        
        # 2. Encode positive embeddings: (B, H)
        pos_emb = model(positives)
        
        # 3. Compute MNR Loss với masking
        # - Samples có cùng id sẽ không bị coi là negative
        # - Samples có cùng positive text sẽ không bị coi là negative
        loss = self.mnr_loss(
            query=query_emb, 
            positive=pos_emb, 
            ids=ids,
            positive_texts=positives
        )
        
        if return_outputs:
            return loss, {"query": query_emb, "positive": pos_emb}
        return loss

# --- 5. MAIN ---
def main():
    # Load Backbone (Load vào CPU trước, DDP sẽ tự move sang GPU)
    qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True)
    aiteam = SentenceTransformer("AITeamVN/Vietnamese_Embedding", trust_remote_code=True)

    # Khởi tạo model
    model = AttentionFusionModel(qwen, aiteam)
    
    # Dataset với format mới (VLSP + Zalo merged)
    dataset = PositiveOnlyDataset("../dataset/text_cache/train_merged_vlsp_zalo_bkai.json")
    
    # Training Arguments
    training_args = TrainingArguments(
        output_dir="./self_attention_v2_1024_vlsp_zalo_bkai_mnr",
        num_train_epochs=10,
        per_device_train_batch_size=512,  # Batch lớn hơn cho in-batch negatives
        learning_rate=1e-4,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        warmup_ratio=0.1,                # 10% steps đầu dùng để warm-up
        lr_scheduler_type="cosine",
        # DDP Config
        ddp_find_unused_parameters=False,
        save_total_limit=1,
        remove_unused_columns=False,
        report_to="tensorboard",
        dataloader_num_workers=6
    )
    
    trainer = DDPTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=PositiveOnlyCollator()
    )
    
    trainer.train()
       
    # Cleanup DDP process group
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main()