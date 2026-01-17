from transformers import Trainer
import torch
import torch.nn.functional as F

from transformers import Trainer
import torch
import torch.nn as nn

class DualGPUTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # inputs lấy từ TextCollator
        anchors = inputs['anchor']       # List[str]
        positives = inputs['positive']   # List[str]
        neg_lists = inputs['negatives']  # List[List[str]]
        
        # 1. Forward Anchor
        anchor_emb = model(anchors)
        
        # 2. Forward Positive
        pos_emb = model(positives)
        
        # 3. Forward Negatives (Flatten ra để encode 1 lần cho nhanh)
        flat_negs = [n for sublist in neg_lists for n in sublist]
        flat_neg_emb = model(flat_negs)
        
        # Reshape lại: (Batch, K, Hidden)
        B = len(anchors)
        K = len(neg_lists[0]) 
        neg_emb = flat_neg_emb.view(B, K, -1)
        
        # 4. Tính InfoNCE Loss
        pos_emb = pos_emb.unsqueeze(1)
        candidates = torch.cat([pos_emb, neg_emb], dim=1)
        
        scores = torch.bmm(candidates, anchor_emb.unsqueeze(2)).squeeze(2) * 20.0
        labels = torch.zeros(B, dtype=torch.long, device=scores.device)
        
        loss = nn.functional.cross_entropy(scores, labels)
        
        if return_outputs:
            return loss, {"anchor": anchor_emb}
        return loss

    # --- SỬA LỖI Ở ĐÂY ---
    
    # 1. Ngăn Trainer tự di chuyển model
    # def _move_model_to_device(self, model, device):
    #     pass

    # # 2. Ngăn Trainer bọc model vào DataParallel (Đây là hàm sửa lỗi của bạn)
    # def _wrap_model(self, model, training=True, dataloader=None):
    #     # Trả về nguyên model gốc, không bọc gì cả
    #     return model