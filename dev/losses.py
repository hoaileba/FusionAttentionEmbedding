from torch import nn
import torch
import torch.nn as nn
import torch.nn.functional as F

class HardNegativeInfoNCELoss(nn.Module):
    def __init__(self, scale: float = 20.0):
        super().__init__()
        self.scale = scale
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, anchor_emb, positive_emb, negative_embs):
        """
        anchor_emb: (Batch, Hidden)
        positive_emb: (Batch, Hidden)
        negative_embs: (Batch, K_Negatives, Hidden) -> Ví dụ: (Batch, 32, 1024)
        """
        # 1. Tính điểm với Positive (Batch, 1)
        # Tích vô hướng: (B, H) . (B, H) -> (B, 1)
        pos_scores = torch.sum(anchor_emb * positive_emb, dim=1, keepdim=True) * self.scale
        
        # 2. Tính điểm với list Hard Negatives (Batch, K)
        # anchor unsqueeze: (B, 1, H)
        # negative_embs: (B, K, H)
        # Batch Matrix Multiplication: (B, K, H) x (B, H, 1) -> (B, K, 1) -> squeeze -> (B, K)
        neg_scores = torch.bmm(negative_embs, anchor_emb.unsqueeze(2)).squeeze(2) * self.scale
        
        # 3. Gom lại thành Logits (Batch, 1 + K)
        # Cột 0 là Positive, cột 1->K là Hard Negatives
        logits = torch.cat([pos_scores, neg_scores], dim=1)
        
        # 4. Labels: Mục tiêu luôn là cột 0
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        
        return self.cross_entropy(logits, labels)

class InfoNCELoss(nn.Module):
    def __init__(self, scale: float = 20.0):
        super().__init__()
        self.scale = scale # Tương đương với 1 / temperature (0.05)
        self.cross_entropy_loss = nn.CrossEntropyLoss()

    def forward(self, anchor_emb, positive_emb, negative_emb):
        # anchor_emb: (B, H)
        # positive_emb: (B, H)
        # negative_emb: (B, H)
        
        # 1. Tính Similarity giữa Anchor và Positive (In-batch positives)
        # (B, H) @ (H, B) -> (B, B)
        # Đường chéo chính là cặp đúng (A_i, P_i), còn lại là (A_i, P_j) - in-batch negatives
        scores = torch.matmul(anchor_emb, positive_emb.transpose(0, 1)) * self.scale
        
        # 2. Tính Similarity giữa Anchor và Hard Negative
        # Diagonal của kết quả này là (A_i, N_i)
        hard_neg_scores = torch.matmul(anchor_emb, negative_emb.transpose(0, 1)) * self.scale
        
        # Chúng ta chỉ quan tâm đến Hard Negative tương ứng của Anchor đó (phần tử chéo)
        # Tuy nhiên, cách mạnh mẽ nhất (MNRL) là coi TẤT CẢ Hard Negatives trong batch đều là negative của Anchor hiện tại
        # Ghép lại: [In-batch Positives | Hard Negatives] -> Kích thước (B, B + B)
        all_scores = torch.cat([scores, hard_neg_scores], dim=1)
        
        # Label: Mục tiêu là cột thứ i (Positive tương ứng)
        labels = torch.arange(all_scores.size(0), device=all_scores.device)
        
        return self.cross_entropy_loss(all_scores, labels)