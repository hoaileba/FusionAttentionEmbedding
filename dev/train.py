from transformers import TrainingArguments
from attention_fusion import AttentionFusionModel
from raw_loader import RawTextDataset, TextCollator
from lightweight import DualGPUTrainer
from sentence_transformers import SentenceTransformer
from safetensors.torch import load_file
import torch
import torch.serialization
import numpy as np

# Allow numpy objects to be loaded safely from checkpoints
torch.serialization.add_safe_globals([
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
    np.core.multiarray.scalar,
    # np.random.__generator_ctor,
    np.random.Generator,
    # np.random._pickle.__generator_ctor,
    # np.random._pickle.__randomstate_ctor,
])

def main():
    # Load 2 model backbone
    # Lưu ý: Chưa cần .to(device) ở đây, class AttentionFusionModel sẽ tự làm
    qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True)
    # qwen.max_seq_length = 1024 # Giới hạn token để tránh OOM
    
    aiteam = SentenceTransformer("AITeamVN/Vietnamese_Embedding", trust_remote_code=True)
    # aiteam.max_seq_length = 1024

    # Init Fusion Model (Sẽ tự đẩy sang GPU 0 và 1)
    model = AttentionFusionModel(qwen, aiteam)
    
    # Dataset
    dataset = RawTextDataset("../dataset/text_cache/train_processed.json")
    
    # Args
    args = TrainingArguments(
        output_dir="./dual_gpu_fusion",
        num_train_epochs=12,
        per_device_train_batch_size=4, # Batch nhỏ vì load cả model
        gradient_accumulation_steps=4, # Tăng batch ảo lên 16
        learning_rate=1e-4,
        bf16=True,
        logging_steps=10,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to="tensorboard",
        no_cuda=False # Để CustomTrainer tự quản lý
    )
    
    trainer = DualGPUTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=TextCollator()
    )
    
    print("Start training...")
    trainer.train()
    
    # Save Fusion Layer
    torch.save(model.attention_fusion.state_dict(), "fusion_layer.pth")

def train_continue():
    # 1. Khởi tạo lại kiến trúc y hệt lúc trước
    # Lưu ý: input_dim phải khớp (ví dụ 1024)
    qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True)
    # qwen.max_seq_length = 1024 # Giới hạn token để tránh OOM
    
    aiteam = SentenceTransformer("AITeamVN/Vietnamese_Embedding", trust_remote_code=True)
    # aiteam.max_seq_length = 1024
    model = AttentionFusionModel(qwen, aiteam)
    # state_dict = load_file("dual_gpu_fusion/checkpoint-2088/model.safetensors")
    # missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    
    # 2. Load trọng số đã train (Ví dụ file bạn đã lưu sau epoch 5)
    # weight_path = "./dual_gpu_fusion/best_fusion_model.pth" # Hoặc đường dẫn file .pth của bạn
    # print(f"Loading weights from {weight_path}...")
    
    # Load state dict
    # state_dict = torch.load(weight_path)
    # model.load_state_dict(state_dict)
    
    # Đưa model lên GPU
    model.to("cuda")
    
    # 3. Thiết lập Training Arguments
    # Lưu ý: Ở đây ta coi như train mới, nên epoch đếm từ 0 đến 5 tiếp theo
    training_args = TrainingArguments(
        output_dir="./fusion_result_continued", # Đổi tên folder output để không đè cái cũ
        num_train_epochs=10,     # Train thêm 5 epoch nữa
        per_device_train_batch_size=4, 
        gradient_accumulation_steps=4,
        learning_rate=8e-5,     # MẸO: Nên giảm LR xuống thấp hơn lúc đầu một chút (ví dụ 1e-3 -> 5e-4) để tinh chỉnh
        save_strategy="epoch",
        logging_steps=10,
        bf16=True,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to="tensorboard"
    )
    
    # 4. Load Dataset (Giữ nguyên như cũ)
    train_dataset = RawTextDataset("../dataset/text_cache/train_processed.json")
    
    # 5. Khởi tạo Trainer
    trainer = DualGPUTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=TextCollator(),
    )
    
    print("Continuing training for 5 more epochs...")
    # print(f"Resuming training from: {checkpoint_path}")
    
    # --- LỆNH QUAN TRỌNG NHẤT ---
    # resume_from_checkpoint=True: Tự tìm checkpoint mới nhất trong output_dir
    # resume_from_checkpoint=path: Resume từ checkpoint cụ thể
    trainer.train(resume_from_checkpoint="./dual_gpu_fusion/checkpoint-2000")
    
    # Lưu kết quả mới
    torch.save(model.state_dict(), "./fusion_result_continued/final_model_v3.pth")

if __name__ == "__main__":
    train_continue()
# if __name__ == "__main__":
#     main()