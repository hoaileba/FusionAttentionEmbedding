import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim, attention_dim):
        """
        Triển khai lớp Attention dựa trên công thức được cung cấp.

        Args:
            hidden_dim (int): Kích thước của context vector c_i (đầu ra của CNN).
            attention_dim (int): Kích thước của không gian ẩn attention (kích thước của q và đầu ra của V).
        """
        super(AttentionLayer, self).__init__()

        # Lớp tuyến tính thực hiện phần: V * c_i + v
        # Input: (batch, seq_len, hidden_dim) -> Output: (batch, seq_len, attention_dim)
        self.linear_V = nn.Linear(hidden_dim, attention_dim, bias=True)

        # Lớp tuyến tính thực hiện phần: q^T * ...
        # Đây là vector truy vấn q có thể học được.
        # Input: (batch, seq_len, attention_dim) -> Output: (batch, seq_len, 1)
        self.linear_q = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, C):
        """
        Args:
            C (torch.Tensor): Tensor chứa các context vectors c_i.
                              Shape: (batch_size, sequence_length, hidden_dim)

        Returns:
            r (torch.Tensor): Vector đại diện cuối cùng.
                              Shape: (batch_size, hidden_dim)
            alphas (torch.Tensor): Trọng số attention để trực quan hóa (tùy chọn).
                                   Shape: (batch_size, sequence_length)
        """
        # --- Bước 1: Tính điểm liên kết (Formula 2) ---
        # a_i = q^T tanh(V * c_i + v)

        # 1.1: Chiếu C qua V và cộng bias v, sau đó qua tanh
        # projection shape: (batch_size, seq_len, attention_dim)
        projection = torch.tanh(self.linear_V(C))

        # 1.2: Nhân với vector truy vấn q (thực hiện bằng linear_q)
        # scores (a_i) shape: (batch_size, seq_len, 1)
        scores = self.linear_q(projection)

        # Loại bỏ chiều cuối cùng có kích thước 1
        # scores shape: (batch_size, seq_len)
        scores = scores.squeeze(-1)

        # --- Bước 2: Tính trọng số Attention (Formula 3) ---
        # alpha_i = exp(a_i) / sum(exp(a_j))
        # Áp dụng softmax trên chiều sequence (dim=1)
        # alphas shape: (batch_size, seq_len)
        alphas = F.softmax(scores, dim=1)

        # --- Bước 3: Tính vector đại diện cuối cùng (Formula 4 & Hình ảnh r) ---
        # r = sum(alpha_i * c_i)

        # Để thực hiện phép nhân có trọng số và tổng hiệu quả, chúng ta dùng batch matrix multiplication (bmm).
        # Cần thay đổi kích thước alphas thành (batch_size, 1, seq_len)
        alphas_expanded = alphas.unsqueeze(1)

        # Thực hiện bmm: (b, 1, seq_len) x (b, seq_len, hidden_dim) -> (b, 1, hidden_dim)
        r = torch.bmm(alphas_expanded, C)

        # Loại bỏ chiều thứ 1 để có output (batch_size, hidden_dim)
        r = r.squeeze(1)

        return r

# ==========================================
# Ví dụ kiểm tra (Sanity Check)
# ==========================================
if __name__ == "__main__":
    # Giả lập các tham số
    BATCH_SIZE = 4
    SEQ_LEN = 2      # M trong công thức
    HIDDEN_DIM = 64   # Kích thước của c_i
    ATTN_DIM = 32     # Kích thước không gian attention bên trong

    # Tạo dữ liệu đầu vào giả lập (đầu ra từ CNN)
    # C shape: (Batch, M, Hidden Dim)
    dummy_C = torch.randn(BATCH_SIZE, SEQ_LEN, HIDDEN_DIM)

    # Khởi tạo lớp Attention
    attention_layer = AttentionLayer(hidden_dim=HIDDEN_DIM, attention_dim=ATTN_DIM)

    # Forward pass
    final_r, attention_weights = attention_layer(dummy_C)

    print("Shape đầu vào C:", dummy_C.shape)
    print("-" * 30)
    print("Shape đầu ra r (vector đại diện):", final_r.shape)
    print("Shape trọng số attention (alphas):", attention_weights.shape)

    # Kiểm tra xem trọng số attention có tổng bằng 1 không
    print("-" * 30)
    print("Tổng của trọng số attention cho sample đầu tiên (nên gần bằng 1):")
    print(torch.sum(attention_weights[0]).item())

    assert final_r.shape == (BATCH_SIZE, HIDDEN_DIM), "Shape đầu ra r không đúng!"
    assert attention_weights.shape == (BATCH_SIZE, SEQ_LEN), "Shape weights không đúng!"
    print("\nKiểm tra hoàn tất: Kích thước đầu ra chính xác.")