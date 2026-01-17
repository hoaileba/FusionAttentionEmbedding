import json
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import pandas as pd 
from tqdm import tqdm

tokenizer_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
tokenizer_aiteam = AutoTokenizer.from_pretrained("AITeamVN/Vietnamese_Embedding")


with open("../dataset/text_cache/train_processed.json", "r", encoding="utf-8") as f:
    data = json.load(f)


stat = []
for sample in tqdm(data):
    question = sample["question"]
    positive_samples = sample["positive"]
    negative_samples = sample["negatives"]
    # tokenized_question = tokenizer_qwen.encode(question, return_tensors="pt")
    # tokenized_positive_samples = tokenizer_qwen.encode(positive_samples, return_tensors="pt")
    # tokenized_negative_samples = tokenizer_qwen.encode(negative_samples, return_tensors="pt")
    
    for neg in negative_samples:   
        content_qwen = tokenizer_qwen.encode(neg, add_special_tokens=False)
        content_aiteam = tokenizer_aiteam.encode(neg, add_special_tokens=False)
        mean_neg_len = (len(content_qwen) + len(content_aiteam)) / 2
        stat.append({
            "mean_neg_len": mean_neg_len,
            "len_qwen": len(content_qwen),
            "len_aiteam": len(content_aiteam),

        })
    

df = pd.DataFrame(stat)
print(df.describe())