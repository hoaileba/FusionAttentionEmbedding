import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
import math
from sentence_transformers import SentenceTransformer

class SelfAttentionPoolingv2(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = None, num_heads: int = 8, dropout: float = 0.1):
        """
        Pooling layer sử dụng cơ chế Attention để tổng hợp thông tin từ nhiều nguồn (vectors).
        
        Args:
            input_dim (int): Kích thước vector đầu vào (Hidden size), ví dụ 1024.
            output_dim (int): Kích thước vector đầu ra. Nếu None, giữ nguyên input_dim.
            num_heads (int): Số lượng head chia nhỏ vector. input_dim phải chia hết cho num_heads.
            dropout (float): Tỷ lệ dropout.
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim if output_dim is not None else input_dim
        
        # 1. Vector "Query" học được: Đóng vai trò như một câu hỏi tổng quát
        # "Thông tin nào quan trọng nhất trong các vector đầu vào?"
        # Shape: (1, 1, input_dim)
        self.query_token = nn.Parameter(torch.randn(1, 1, input_dim))
        
        # 2. Multihead Attention (Chuẩn PyTorch)
        # batch_first=True giúp input có dạng (Batch, Seq_Len, Dim)
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=input_dim, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True
        )
        
        # 3. Feed Forward & Norm (Cấu trúc giống Transformer Block để mạnh hơn)
        self.layer_norm = nn.LayerNorm(input_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(input_dim, input_dim * 4),
            nn.GELU(),
            nn.Linear(input_dim * 4, input_dim),
            nn.Dropout(dropout)
        )
        self.final_norm = nn.LayerNorm(input_dim)
        
        # 4. Dimension Reduction Layer (nếu output_dim khác input_dim)
        # Giảm chiều từ input_dim -> output_dim
        if self.output_dim != input_dim:
            self.dim_reduction = nn.Sequential(
                nn.Linear(input_dim, self.output_dim),
                nn.LayerNorm(self.output_dim),
                nn.GELU(),
                # nn.Dropout(dropout)
            )
        else:
            self.dim_reduction = nn.Identity()
        
        # Khởi tạo weight cho query nhỏ để tránh bão hòa sớm
        nn.init.normal_(self.query_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor shape (Batch_Size, Seq_Len, Input_Dim)
               Với bài toán của bạn: Seq_Len = 2 (Qwen + AITeam)
        Returns:
            Pooled tensor shape (Batch_Size, Output_Dim)
        """
        B = x.size(0)
        
        # Bước 1: Mở rộng Query Token cho cả Batch
        # (1, 1, Dim) -> (Batch, 1, Dim)
        query = self.query_token.expand(B, -1, -1)
        
        # Bước 2: Attention
        # Query: Vector học được (đích đến)
        # Key, Value: Các vector đầu vào (Qwen, AITeam)
        # Output shape: (Batch, 1, Dim)
        attn_output, _ = self.multihead_attn(query, x, x)
        
        # Bước 3: Residual Connection + Norm
        # Cộng query gốc vào output (giống skip connection)
        x_pooled = self.layer_norm(query + attn_output)
        
        # Bước 4: Feed Forward (Giúp model biến đổi phi tuyến tính tốt hơn)
        ff_output = self.feed_forward(x_pooled)
        x_pooled = self.final_norm(x_pooled + ff_output)
        
        # Bước 5: Remove dimension 1
        # (Batch, 1, Input_Dim) -> (Batch, Input_Dim)
        x_pooled = x_pooled.squeeze(1)
        
        # Bước 6: Giảm chiều (nếu cần)
        # (Batch, Input_Dim) -> (Batch, Output_Dim)
        return self.dim_reduction(x_pooled)
 

# --- 1. GIỮ NGUYÊN SELF ATTENTION POOLING (KHÔNG SỬA) ---
class SelfAttentionPooling(nn.Module):
    def __init__(self, hidden_size: int, num_queries: int = 1, num_heads: int = None, dropout: float = 0.1):
        super(SelfAttentionPooling, self).__init__()
        self.hidden_size = hidden_size
        self.num_queries = num_queries
        self.num_heads = num_heads if num_heads is not None else hidden_size
        self.head_dim = 512 // num_heads    
        self.tanh = nn.Tanh()
        self.q_tokens = nn.Parameter(torch.randn(1, num_queries, hidden_size))
        self.q_proj = nn.Linear(hidden_size, 512)
        self.k_proj = nn.Linear(hidden_size, 512)
        self.v_proj = nn.Linear(hidden_size, 512)
        self.out_proj = nn.Linear(512, 512)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.size()
        queries = self.q_tokens.expand(B, -1, -1)
        Q = self.q_proj(queries)
        K = self.k_proj(x)
        V = self.v_proj(x)

        Q = Q.view(B, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_weights = (torch.matmul(Q, K.transpose(-2, -1)) /  math.sqrt(self.head_dim))
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        output = torch.matmul(attn_weights, V)
        output = output.transpose(1, 2).contiguous().view(B, self.num_queries, 512)
        output = self.out_proj(output)
        output = self.dropout(output)
        
        output = self.norm(output)
        
        return output.squeeze(1)

# --- 1. SỬA LẠI ATTENTION FUSION CHO DDP ---
# Logic giữ nguyên, chỉ bỏ phần hardcode device cuda:0/cuda:1
class AttentionFusionModel(nn.Module):
    def __init__(self, model_qwen3: SentenceTransformer, model_aiteam: SentenceTransformer):
        super(AttentionFusionModel, self).__init__()
        
        # Không cần self.dev0 hay self.dev1 nữa. 
        # Trong DDP, Trainer sẽ tự động move toàn bộ model này sang đúng GPU của process đó.
        self.model_qwen3 = model_qwen3
        self.model_aiteam = model_aiteam
        self.proj_qwen = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.GELU()
        )
        self.proj_ai = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.GELU()
        )
        self.gate = nn.Sequential(
            nn.Linear(1024 * 3, 1024),
            nn.Sigmoid()
        )
        self.final_norm = nn.LayerNorm(1024)
        # Đóng băng gradient (Giữ nguyên)
        for param in self.model_qwen3.parameters(): param.requires_grad = False
        for param in self.model_aiteam.parameters(): param.requires_grad = False
        # Layer Fusion
        # self.attention_fusion = SelfAttentionPooling(hidden_size=1024, num_queries=1, num_heads=16, dropout=0.05)
        self.attention_fusion = SelfAttentionPoolingv2(input_dim=1024, output_dim=1024, num_heads=16, dropout=0.05)
        # self.attention_fusion = AttentionLayer(hidden_dim=1024, attention_dim=1024)

    def forward(self, text: List[str]) -> torch.Tensor:
        # Dùng inference_mode để tiết kiệm VRAM cho backbone
        with torch.inference_mode():
            # Trong DDP, model_qwen3 và model_aiteam đã nằm trên cùng 1 GPU cục bộ
            # Không cần .to(device) thủ công
            emb_qwen = self.model_qwen3.encode(text, convert_to_tensor=True, show_progress_bar=False)
            emb_aiteam = self.model_aiteam.encode(text, convert_to_tensor=True, show_progress_bar=False)

        # 2. Stack lại: (Batch, 2, 1024)
        # print("emb_qwen", emb_qwen)
        # print("emb_aiteam", emb_aiteam) 
        # features = torch.stack([emb_qwen, emb_aiteam], dim=1)
        proj_qwen = self.proj_qwen(emb_qwen)
        proj_ai = self.proj_ai(emb_aiteam)
        features = torch.stack([proj_qwen, proj_ai], dim=1)
        fused = self.attention_fusion(features) # (B, Output_Dim)
        residual = proj_qwen 
        
        # Tính cổng alpha: Concatenate fused và residual để model so sánh
        gate_input = torch.cat([fused, emb_qwen, emb_aiteam], dim=-1) # (B, 2048)
        alpha = self.gate(gate_input) # (B, 1024) - Giá trị khoảng (0, 1)
        
        # Kết hợp: "Học cái mới nhưng không quên cái cũ"
        # Output = alpha * Fused + (1 - alpha) * Residual
        output = (alpha * fused) + ((1 - alpha) * residual)
        
        # 4. Final Norm & Normalize
        output = self.final_norm(output)
        return F.normalize(output, p=2, dim=1)

        # 3. Qua lớp Fusion
        # fused_output = self.attention_fusion(features)
        # fused_output = self.attention_fusion(features)
        # Chuẩn hóa đầu ra
        # print("fused_output", fused_output)
        # return F.normalize(fused, p=2, dim=1)