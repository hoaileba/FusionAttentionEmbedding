"""
Dense Store - Simple Embedding Generation

Features:
1. Single file processing with specified input file
2. Batch embedding generation (32 texts/batch) for better GPU utilization
3. torch.no_grad() for reduced memory usage during inference
4. Progress bars for monitoring (tqdm)
5. Efficient batch insertion into Milvus (1000 records/batch)
6. Uses GPU 1 (CUDA_VISIBLE_DEVICES=1)

Usage:
    python dense_store.py --file path/to/file.json
    python dense_store.py --file path/to/file.json --max_items 100
"""

from sentence_transformers import SentenceTransformer, CrossEncoder
import torch
import os
import argparse
import numpy as np
from safetensors.torch import load_file

# ========== CẤU HÌNH GPU ==========
# Sử dụng GPU 1 cho toàn bộ quá trình
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
print("=" * 60)
print("GPU Configuration: Using GPU 1 (CUDA_VISIBLE_DEVICES=1)")
print("=" * 60)

# Import sau khi set CUDA_VISIBLE_DEVICES
from model import AttentionFusionModel
from typing import List
from transformers import AutoTokenizer
from DatabaseConnector.milvus.milvus_connector import MilvusConnector
import json
import glob
from pymilvus import CollectionSchema, FieldSchema, DataType
from tqdm import tqdm

# ========== CHUNKING CONFIG ==========
MAX_TOKENS = 1200
WINDOW_SIZE = 1200
OVERLAP = 200
PATH_PRETRAINED = "./self_attention_v2_1024_vlsp_zalo_bkai_mnr_hn/checkpoint-230"
# Global tokenizer for chunking
model_qwen3 = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")

# Load doc name mapping
PATH_MAPPING = "../../data/vlsp/data/mapping_docname_norm.json"
print(f"Loading doc name mapping from: {PATH_MAPPING}")
with open(PATH_MAPPING, "r", encoding="utf-8") as f:
    DOC_NAME_MAPPING = json.load(f)
print(f"Loaded {len(DOC_NAME_MAPPING)} doc name mappings")

# Load reranker for selecting best chunk
print("Loading reranker model...")
reranker = CrossEncoder("AITeamVN/Vietnamese_Reranker", device="cuda")
print("Reranker loaded!")

# Milvus setup
milvus = MilvusConnector(
    uri="http://milvus-standalone-legalrag:19530",
    token="root:Milvus",
    db_name="Master",
)

COLLECTION_NAME = "vlsp_fusion_full_residual_hn"
schema = CollectionSchema(
    fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="chunk_id", dtype=DataType.INT64),
        FieldSchema(name="aid", dtype=DataType.INT64),
        FieldSchema(name="law_id", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="doc_name", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        FieldSchema(name="header", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        FieldSchema(name="summary", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
        FieldSchema(name="augment", dtype=DataType.VARCHAR, max_length=65535, nullable=True),
        FieldSchema(name="vector_content", dtype=DataType.FLOAT_VECTOR, dim=1024),
    ],
    enable_dynamic_field=True,
)
index_params = {
    "index_type": "HNSW",
    "metric_type": "COSINE",
    "params": {"M": 128, "efConstruction": 360}
}
    
milvus.create_collection(
    collection_name=COLLECTION_NAME,
    schema=schema,
    index_params=index_params,
    vector_field=["vector_content"],
)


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

def get_embeddings(model: AttentionFusionModel, text: List[str]) -> List[List[float]]:
    """Generate embeddings for a list of texts"""
    with torch.no_grad():
        embeddings = model(text)
    return embeddings.tolist()

def get_doc_name(law_id: str) -> str:
    """Lấy tên văn bản từ law_id"""
    if law_id and law_id in DOC_NAME_MAPPING:
        return DOC_NAME_MAPPING[law_id].get("name", "")
    return ""

def format_chunk(doc_name: str, text: str) -> str:
    """Format chunk: tên văn bản \n text"""
    if doc_name:
        return f"{doc_name}\n{text}"
    return text

def chunking(content: str) -> List[str]:
    """Split text into overlapping chunks (legacy function for compatibility)"""
    tokens = model_qwen3(content, add_special_tokens=False)['input_ids']
    if len(tokens) <= MAX_TOKENS:
        return [content]
    
    step = WINDOW_SIZE - OVERLAP
    chunks_text = []
    
    for i in range(0, len(tokens), step):
        chunk_ids = tokens[i : i + WINDOW_SIZE]
        chunk_text = model_qwen3.decode(chunk_ids, skip_special_tokens=True)
        chunks_text.append(chunk_text)
        if len(chunk_ids) < WINDOW_SIZE:
            break
    
    if not chunks_text:
        return [content]
    return chunks_text

def parse_augment(augment):
    """Parse augment field to extract header and summary"""
    if not augment:
        return {"header": "", "summary": ""}
    
    try:
        augment_clean = augment.replace("```json", "").replace("```", "")
        augment_data = json.loads(augment_clean)
        return {
            "header": augment_data.get("header", ""),
            "summary": augment_data.get("summary", "")
        }
    except:
        augment_clean = augment.replace("```json", "").replace("```", "")
        parts = augment_clean.split("\n")
        header = ""
        summary = ""
        for part in parts:
            if part.startswith("header:"):
                header = part.replace("\"header\":", "").strip()
            elif part.startswith("summary:"):
                summary = part.replace("\"summary\":", "").strip()
        return {"header": header, "summary": summary}


def load_corpus_mapping(path_corpus):
    """Load corpus and create mapping by aid"""
    mapping_aid = {}
    with open(path_corpus, "r", encoding="utf-8") as f:
        data_corpus = json.load(f)
    
    for item in data_corpus:
        augment_data = parse_augment(item.get("augment"))
        mapping_aid[item["aid"]] = {
            "aid": item["aid"],
            "law_id": item["law_id"],
            "content": item["content"],
            "header": augment_data["header"],
            "summary": augment_data["summary"]
        }
    
    return mapping_aid


def process_single_file(file_path, mapping_aid, model, max_items=None):
    """
    Process a single file and return records.
    
    Chunking logic:
    - Format: tên văn bản \n text
    - Window size: 1200 tokens
    - Overlap: 200 tokens
    """
    print(f"Processing: {file_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Limit items if specified
    if max_items:
        data = data[:max_items]
        print(f"[Worker] Limited to {len(data)} items for testing")
    
    list_record = []
    
    # Batch processing for better GPU utilization
    EMBEDDING_BATCH_SIZE = 16
    
    # Collect all texts and metadata for batch processing
    batch_texts = []
    batch_metadata = []
    
    # Process items with progress bar
    for item in tqdm(data, desc=f"Processing {os.path.basename(file_path)}", unit="item"):
        aid = item["aid"]
        law_id = item["law_id"]
        
        if aid not in mapping_aid:
            continue
        
        content = item["content"]
        header = mapping_aid[aid]["header"]
        summary = mapping_aid[aid]["summary"]
        
        # Lấy tên văn bản từ mapping (giống preprocess_train.py)
        doc_name = get_doc_name(law_id)
        
        # Chunk the content
        chunks = chunking(content)
        
        # Format chunks: doc_name \n chunk
        for chunk in chunks:
            # Format: tên văn bản \n text
            formatted_content = format_chunk(doc_name, chunk)
            
            batch_texts.append(formatted_content)
            batch_metadata.append({
                "aid": aid,
                "law_id": law_id,
                "doc_name": doc_name,
                "content": chunk,  # Store original chunk
                "header": header,
                "summary": summary
            })
            
            # Process batch when it reaches batch size
            if len(batch_texts) >= EMBEDDING_BATCH_SIZE:
                embeddings = get_embeddings(model, batch_texts)
                
                for metadata, embedding in zip(batch_metadata, embeddings):
                    record = {
                        "chunk_id": 0,  # Will be assigned later
                        "aid": metadata["aid"],
                        "law_id": metadata["law_id"],
                        "doc_name": metadata["doc_name"],
                        "content": metadata["content"],
                        "header": metadata["header"],
                        "summary": metadata["summary"],
                        "augment": "",
                        "vector_content": embedding,
                    }
                    list_record.append(record)
                
                # Clear batches
                batch_texts = []
                batch_metadata = []
    
    # Process remaining items in batch
    if batch_texts:
        embeddings = get_embeddings(model, batch_texts)
        
        for metadata, embedding in zip(batch_metadata, embeddings):
            record = {
                "chunk_id": 0,  # Will be assigned later
                "aid": metadata["aid"],
                "law_id": metadata["law_id"],
                "doc_name": metadata["doc_name"],
                "content": metadata["content"],
                "header": metadata["header"],
                "summary": metadata["summary"],
                "augment": "",
                "vector_content": embedding,
            }
            list_record.append(record)
    
    print(f"✓ Completed: {file_path} ({len(list_record)} records)")
    return list_record


def store_embeddings(file_path=None, max_items=None):
    """
    Main function to generate and store embeddings.
    
    Optimizations applied:
    - Batch embedding generation (32 texts at once) for better GPU utilization
    - Efficient memory usage with torch.no_grad()
    - Progress bars for monitoring
    
    Args:
        file_path: Path to specific JSON file to process (required)
        max_items: Limit items to process (None = all items)
    """
    print("=" * 80)
    print(f"Starting embedding generation")
    if max_items:
        print(f"  - Limiting to {max_items} items")
    print("=" * 80)
    
    # Paths
    path_corpus = "../../data/vlsp/aug_chunks/legal_corpus.json"
    checkpoint_path = PATH_PRETRAINED
    
    if not file_path:
        raise ValueError("file_path is required. Use --file argument.")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    print(f"Processing file: {file_path}")
    
    # Load corpus mapping
    print("Loading corpus mapping...")
    mapping_aid = load_corpus_mapping(path_corpus)
    print(f"Loaded {len(mapping_aid)} corpus items")
    
    # Load model
    print("Loading model...")
    model = load_model(checkpoint_path)
    
    # Process the file
    all_records = process_single_file(file_path, mapping_aid, model, max_items)
    
    # Assign chunk_ids sequentially (fast operation)
    print(f"Assigning chunk IDs to {len(all_records)} records...")
    for idx, record in enumerate(all_records, start=1):
        record["chunk_id"] = idx
    
    print(f"Total records generated: {len(all_records)}")
    
    # Insert records in batches
    print("Inserting records into Milvus...")
    batch_size = 1000
    total_batches = (len(all_records) + batch_size - 1) // batch_size
    
    # Use tqdm for batch insertion progress
    for i in tqdm(range(0, len(all_records), batch_size), desc="Inserting batches", unit="batch"):
        batch = all_records[i:i + batch_size]
        
        milvus.insert_records(
            collection_name=COLLECTION_NAME,
            records=batch
        )
    
    print("=" * 80)
    print(f"✓ SUCCESS! Stored {len(all_records)} records to Milvus")
    print(f"  Collection: {COLLECTION_NAME}")
    print(f"  File processed: {file_path}")
    print(f"  Total records: {len(all_records)}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate and store embeddings for a specific file")
    parser.add_argument("--file", type=str, required=True, 
                        help="Path to JSON file to process (e.g., ../../data/vlsp/leaf_chunks_id/file_001.json)")
    parser.add_argument("--max_items", type=int, default=None,
                        help="Maximum number of items to process from the file (default: all)")
    
    args = parser.parse_args()
    
    # Run embedding generation
    store_embeddings(file_path=args.file, max_items=args.max_items)