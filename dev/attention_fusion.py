import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sentence_transformers import SentenceTransformer
import math
from typing import List
import numpy as np
import time
# from dataloader import TripletDataset
# from torch.utils.data import DataLoader
import os

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

class SelfAttentionPooling(nn.Module):
    def __init__(self, hidden_size: int, num_queries: int = 1, num_heads: int = None, dropout: float = 0.1):
        super(SelfAttentionPooling, self).__init__()
        self.hidden_size = hidden_size
        self.num_queries = num_queries
        self.num_heads = num_heads if num_heads is not None else hidden_size
        self.head_dim = hidden_size // num_heads    
        self.tanh = nn.Tanh()
        self.q_tokens = nn.Parameter(torch.randn(1, num_queries, hidden_size))
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.size()
        queries = self.q_tokens.expand(B, -1, -1)
        Q = self.q_proj(queries)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # print(Q.shape, K.shape, V.shape)


        Q = Q.view(B, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # print(Q.shape, K.shape, V.shape)
        attn_weights = (torch.matmul(Q, K.transpose(-2, -1)) /  math.sqrt(self.head_dim))
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)


        # print(attn_weights.shape)
        output = torch.matmul(attn_weights, V)
        # print(output.shape)
        output = output.transpose(1, 2).contiguous().view(B, self.num_queries, self.hidden_size)
        # print(output.shape)
        output = self.out_proj(output)
        output = self.dropout(output)
        
        # Normalization

        output = self.norm(output)
        
        return output.squeeze(1)

class AttentionFusionModel(nn.Module):
    def __init__(self, model_qwen3: SentenceTransformer, model_aiteam: SentenceTransformer):
        super(AttentionFusionModel, self).__init__()
        
        # --- CẤU HÌNH DUAL GPU ---
        self.dev0 = torch.device("cuda:0")
        self.dev1 = torch.device("cuda:1")
        
        print(f"Moving Qwen to {self.dev0}...")
        self.model_qwen3 = model_qwen3.to(self.dev1)
        
        print(f"Moving AITeam to {self.dev1}...")
        self.model_aiteam = model_aiteam.to(self.dev0)
        
        # Đóng băng gradient
        for param in self.model_qwen3.parameters(): param.requires_grad = False
        for param in self.model_aiteam.parameters(): param.requires_grad = False
            
        # Layer Fusion nằm ở GPU 0 (Nơi tính Loss)
        self.attention_fusion = SelfAttentionPooling(hidden_size=1024, num_queries=1, num_heads=16, dropout=0.1).to(self.dev0)

    def forward(self, text: List[str]) -> torch.Tensor:
        # Dùng inference_mode thay vì no_grad để PyTorch không lưu cache activation
        # Đây là cách "Clear activation" hiệu quả nhất
        with torch.inference_mode():
            # Encode song song (nhưng Python chạy tuần tự lệnh, GPU xử lý async)
            # Qwen chạy trên GPU 0
            emb_qwen = self.model_qwen3.encode(text, convert_to_tensor=True, show_progress_bar=False)
            
            # AITeam chạy trên GPU 1
            emb_aiteam = self.model_aiteam.encode(text, convert_to_tensor=True, show_progress_bar=False)
            
            # --- CẦU NỐI ---
            # Chuyển kết quả AITeam về GPU 0 để gộp
            # emb_aiteam = emb_aiteam.to(self.dev0)

        # 2. Stack lại: (Batch, 2, 1024) - Lúc này cả 2 đã ở GPU 0
        features = torch.stack([emb_qwen, emb_aiteam], dim=1)
        
        # 3. Qua lớp Fusion (Có Gradients)
        fused_output = self.attention_fusion(features)

        # Chuẩn hóa đầu ra (Quan trọng cho InfoNCE)
        return F.normalize(fused_output, p=2, dim=1)


# if __name__ == "__main__":
#     x = torch.randn(1, 2, 1024)
#     path_data = "../dataset/train.json"
#     dataset = AttentionDataset(path_data,batch_negative_samples=16)
#     print(len(dataset))
#     dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=lambda x: x)
#     model_qwen3 = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
#     model_aiteam = SentenceTransformer("AITeamVN/Vietnamese_Embedding")
#     model_qwen3.to("cuda").eval()
#     model_aiteam.to("cuda").eval()
#     model = AttentionFusionModel(model_qwen3, model_aiteam).to("cuda").eval()
#     for batch in dataloader:
#         print(batch["question"])
#         print(batch["positive"])
#         print(len(batch["negatives"]))
#         print(batch["negatives"])
#         # break
#         # print("--------------------------------")
#         start_time = time.time()
#         output = model(batch["negatives"])
#         print(output.shape)
#         end_time = time.time()
#         print(f"Time taken: {end_time - start_time} seconds")
        # break