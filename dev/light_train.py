import os
import torch
from transformers import TrainingArguments
from dataloader import JsonVectorDataset, FusionCollator
# from losses import ListwiseInfoNCELoss
from lightweight import FusionTrainer, ListwiseInfoNCELoss
from lightweight import LightWeightFusionModel


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Load Dataset
    # Lưu ý: JSON phải chứa vector (list float), không phải text
    train_dataset = JsonVectorDataset("../dataset/embedding_cache")
    
    # 2. Model Setup
    # Hãy đảm bảo input_dim khớp với output của Qwen (thường là 1024 hoặc 1536 tùy version)
    model = LightWeightFusionModel(input_dim=1024) 
    model.to(device)
    
    # 3. Training Config
    training_args = TrainingArguments(
        output_dir="./fusion_v3_json",
        num_train_epochs=5,
        per_device_train_batch_size=128, # Batch lớn được vì dữ liệu là Vector
        learning_rate=1e-3,              # LR 1e-3 hoặc 5e-4 cho lớp linear
        warmup_ratio=0.1,
        save_strategy="epoch",
        logging_steps=10,
        bf16=True,                       # Tối ưu cho A100
        dataloader_num_workers=0,        # Set 0 để tránh shared memory error (có thể tăng nếu có đủ shm)
        remove_unused_columns=False,     # QUAN TRỌNG: Để không bị xóa cột custom
        report_to="tensorboard"
    )
    
    # 4. Initialize Trainer
    trainer = FusionTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=FusionCollator(max_negatives=32),
        loss_func=ListwiseInfoNCELoss(scale=20.0)
    )
    
    print("Start Training...")
    trainer.train()
    
    # Save
    torch.save(model.state_dict(), "./fusion_v3_json/final_model.pth")
    print("Done!")

if __name__ == "__main__":
    main()