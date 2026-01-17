from ddp_train import AttentionFusionModel
from sentence_transformers import SentenceTransformer
from safetensors.torch import load_file
import torch
import os

def load_model(checkpoint_path: str = None, device: str = "cuda"):
    """
    Load AttentionFusionModel with optional pretrained weights.
    
    Args:
        checkpoint_path: Path to checkpoint directory (contains model.safetensors) 
                        or direct path to .pth file
        device: Device to load model on
    """
    # Load base models
    qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True)
    aiteam = SentenceTransformer("AITeamVN/Vietnamese_Embedding", trust_remote_code=True)
    
    # Create fusion model
    model = AttentionFusionModel(qwen, aiteam)
    
    # Load checkpoint weights
    if checkpoint_path and os.path.exists(checkpoint_path):
        if os.path.isdir(checkpoint_path):
            # HuggingFace Trainer checkpoint directory
            safetensors_path = os.path.join(checkpoint_path, "model.safetensors")
            if os.path.exists(safetensors_path):
                state_dict = load_file(safetensors_path, device=device)
                # print(state_dict.keys())
                # only load attention_fusion weights, proj_qwen, proj_ai, cnn weights
                # state_dict = {k: v for k, v in state_dict.items() if k in ['attention_fusion.linear_V.bias', 'attention_fusion.linear_V.weight', 'attention_fusion.linear_q.weight', 'cnn.bias', 'cnn.weight', 'proj_qwen.weight', 'proj_qwen.bias', 'proj_ai.weight', 'proj_ai.bias']}
                model.load_state_dict(state_dict, strict=False)
                print(f"✓ Loaded checkpoint from: {safetensors_path}")
            else:
                raise FileNotFoundError(f"model.safetensors not found in {checkpoint_path}")
        elif checkpoint_path.endswith(".pth"):
            # Legacy .pth format (attention_fusion only)
            state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
            state_dict = {k: v for k, v in state_dict.items() if k in ['attention_fusion.linear_V.bias', 'attention_fusion.linear_V.weight', 'attention_fusion.linear_q.weight', 'cnn.bias', 'cnn.weight', 'proj_qwen.weight', 'proj_qwen.bias', 'proj_ai.weight', 'proj_ai.bias']}
            model.load_state_dict(state_dict, strict=False)
            print(f"✓ Loaded attention_fusion weights from: {checkpoint_path}")
    
    # Move entire model to device
    model = model.to(device)
    model.eval()
    
    return model

# Load model from checkpoint-920
model = load_model(
    checkpoint_path="./ddp_fusion_self_attention_v1_vlsp_zalo_bkai_mnr/checkpoint-186", 
    device="cuda"
)

# model = SentenceTransformer("AITeamVN/Vietnamese_Embedding", trust_remote_code=True)
qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True)
aiteam = SentenceTransformer("AITeamVN/Vietnamese_Embedding", trust_remote_code=True)
# model = AttentionFusionModel(qwen, aiteam)
# model = model.to("cuda")
# model.eval()
# Test inference
question = "Thưa luật sư tôi có đăng ký kết hôn trên pháp luật nhưng nay vợ chồng bỏ nhau theo phong tục tập quán như vậy tôi có được phép kết hôn với người khác không ạ?"
positive = "Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\nc) Người đang có vợ, có chồng mà kết hôn hoặc chung sống như vợ chồng với người khác hoặc chưa có vợ, chưa có chồng mà kết hôn hoặc chung sống như vợ chồng với người đang có chồng, có vợ;"
negative = "Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\na) Kết hôn giả tạo, ly hôn giả tạo;"

print("Fusion:")
text = ['Luật Hôn Nhân và Gia Đình\n1. Quan hệ hôn nhân và gia đình được xác lập, thực hiện theo quy định của Luật này được tôn trọng và được pháp luật bảo vệ.', 'Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\na) Kết hôn giả tạo, ly hôn giả tạo;', 'Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\nb) Tảo hôn, cưỡng ép kết hôn, lừa dối kết hôn, cản trở kết hôn;', 'Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\nc) Người đang có vợ, có chồng mà kết hôn hoặc chung sống như vợ chồng với người khác hoặc chưa có vợ, chưa có chồng mà kết hôn hoặc chung sống như vợ chồng với người đang có chồng, có vợ;', 'Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\nd) Kết hôn hoặc chung sống như vợ chồng giữa những người cùng dòng máu về trực hệ; giữa những người có họ trong phạm vi ba đời; giữa cha, mẹ nuôi với con nuôi; giữa người đã từng là cha, mẹ nuôi với con nuôi, cha chồng với con dâu, mẹ vợ với con rể, cha dượng với con riêng của vợ, mẹ kế với con riêng của chồng;', 'Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\nđ) Yêu sách của cải trong kết hôn;', 'Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\ne) Cưỡng ép ly hôn, lừa dối ly hôn, cản trở ly hôn;', 'Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\ng) Thực hiện sinh con bằng kỹ thuật hỗ trợ sinh sản vì mục đích thương mại, mang thai hộ vì mục đích thương mại, lựa chọn giới tính thai nhi, sinh sản vô tính;', 'Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\nh) Bạo lực gia đình;', 'Luật Hôn Nhân và Gia Đình\n2. Cấm các hành vi sau đây:\ni) Lợi dụng việc thực hiện quyền về hôn nhân và gia đình để mua bán người, bóc lột sức lao động, xâm phạm tình dục hoặc có hành vi khác nhằm mục đích trục lợi.', 'Luật Hôn Nhân và Gia Đình\n3. Mọi hành vi vi phạm pháp luật về hôn nhân và gia đình phải được xử lý nghiêm minh, đúng pháp luật.Cơ quan, tổ chức, cá nhân có quyền yêu cầu Tòa án, cơ quan khác có thẩm quyền áp dụng biện pháp kịp thời ngăn chặn và xử lý người có hành vi vi phạm pháp luật về hôn nhân và gia đình.', 'Luật Hôn Nhân và Gia Đình\n4. Danh dự, nhân phẩm, uy tín, bí mật đời tư và các quyền riêng tư khác của các bên được tôn trọng, bảo vệ trong quá trình giải quyết vụ việc về hôn nhân và gia đình.']

embedding = model(text)
print(embedding)
for e in embedding:
    print(e)
with torch.no_grad():
    # embedding = model([question, positive, negative])
    q_embedding = model([question])
    p_embedding = model([positive])
    n_embedding = model([negative])

    print(q_embedding)
    print("-"*100)
    print(p_embedding)
    print("-"*100)
    print(n_embedding)
    print("-"*100)
    cosine_similarity = torch.nn.functional.cosine_similarity(q_embedding, p_embedding, dim=1)
    print(f"Cosine similarity (positive): {cosine_similarity}")   
    cosine_similarity_n = torch.nn.functional.cosine_similarity(q_embedding, n_embedding, dim=1)   
    print(f"Cosine similarity (negative): {cosine_similarity_n}")
#     print(f"Cosine similarity (negative): {cosine_similarity_n}")

# print("Qwen3:")
# with torch.no_grad():
#     q_embedding = qwen.encode([question], convert_to_tensor=True, show_progress_bar=False)
#     p_embedding = qwen.encode([positive], convert_to_tensor=True, show_progress_bar=False)
#     n_embedding = qwen.encode([negative], convert_to_tensor=True, show_progress_bar=False)
#     cosine_similarity = torch.nn.functional.cosine_similarity(q_embedding, p_embedding, dim=1)
#     cosine_similarity_n = torch.nn.functional.cosine_similarity(q_embedding, n_embedding, dim=1)
#     print(f"Cosine similarity (positive): {cosine_similarity}")
#     print(f"Cosine similarity (negative): {cosine_similarity_n}")

# print("AITeamVN:")
# with torch.no_grad():
#     q_embedding = aiteam.encode([question], convert_to_tensor=True, show_progress_bar=False)
#     p_embedding = aiteam.encode([positive], convert_to_tensor=True, show_progress_bar=False)
#     n_embedding = aiteam.encode([negative], convert_to_tensor=True, show_progress_bar=False)
#     cosine_similarity = torch.nn.functional.cosine_similarity(q_embedding, p_embedding, dim=1)
#     cosine_similarity_n = torch.nn.functional.cosine_similarity(q_embedding, n_embedding, dim=1)
#     print(f"Cosine similarity (positive): {cosine_similarity}")
#     print(f"Cosine similarity (negative): {cosine_similarity_n}")

# print("concat Qwen3 + AITeamVN:")
# with torch.no_grad():
#     q_embedding = torch.cat([qwen.encode([question], convert_to_tensor=True, show_progress_bar=False), aiteam.encode([question], convert_to_tensor=True, show_progress_bar=False)], dim=1)
#     p_embedding = torch.cat([qwen.encode([positive], convert_to_tensor=True, show_progress_bar=False), aiteam.encode([positive], convert_to_tensor=True, show_progress_bar=False)], dim=1)
#     n_embedding = torch.cat([qwen.encode([negative], convert_to_tensor=True, show_progress_bar=False), aiteam.encode([negative], convert_to_tensor=True, show_progress_bar=False)], dim=1)

    
#     cosine_similarity = torch.nn.functional.cosine_similarity(q_embedding, p_embedding, dim=1)
#     cosine_similarity_n = torch.nn.functional.cosine_similarity(q_embedding, n_embedding, dim=1)
#     print(f"Cosine similarity (positive): {cosine_similarity}")
#     print(f"Cosine similarity (negative): {cosine_similarity_n}")