from sentence_transformers import SentenceTransformer
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import List, Dict, Any
from dataclasses import dataclass
import json, os
from DatabaseConnector.milvus.milvus_connector import MilvusConnector
from ddp_train import AttentionFusionModel
from tqdm import tqdm
from safetensors.torch import load_file

milvus = MilvusConnector(
    uri="http://milvus-standalone-legalrag:19530",
    token="root:Milvus",
    db_name="Master",
)

COLLECTION_NAME = "vlsp_fusion_full_residual_hn"
path_private_test = "../../data/vlsp/data/private_test.json"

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

def get_embeddings(query: str, model: AttentionFusionModel) -> List[float]:
    with torch.inference_mode():
        embedding = model([query])
    return embedding.tolist()[0]

def retrieval(query: str, limit: int) -> List[Dict]:
    embedding = get_embeddings(query, model)
    result = milvus.search_records(
        collection_name=COLLECTION_NAME,
        query_vector=embedding,
        limit=limit,
        output_fields=["chunk_id", "aid", "law_id", "content", "header", "summary", "augment"],
        vector_field="vector_content",
        search_params={"M": 128, "efConstruction": 200}
    )
    return result

if __name__ == "__main__":
    model = load_model(checkpoint_path="./self_attention_v2_1024_vlsp_zalo_bkai_mnr_hn/checkpoint-230", device="cuda:1")
    with open(path_private_test, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = []
    # data = [
    #     {
    #         "question": "Thưa luật sư tôi có đăng ký kết hôn trên pháp luật nhưng nay vợ chồng bỏ nhau theo phong tục tập quán như vậy tôi có được phép kết hôn với người khác không ạ?",
    #         "id": 123456
    #     }
    # ]
    for item in tqdm(data):
        question = item["question"]
        relevant_laws = []
        id_sample = item["qid"]
        result = retrieval(question, 1000)
        for r in result:
            aid = r.get("aid")
            if aid not in relevant_laws:
                relevant_laws.append(aid)

        results.append({
            "id": id_sample,
            "question": question,
            "relevant_laws": relevant_laws,
            "raw_results": result
        })
    with open("./results/results_fusion_512_residual_private_test.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    