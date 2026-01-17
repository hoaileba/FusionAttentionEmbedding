import json 

path = "../dataset/train.json"
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

processed = []
for item in data:
    question = item["question"]
    positives = item["positive_samples"]
    negatives = item["negative_samples"]
    for positive in positives:
        processed.append(
            {
                "question": question,
                "positive": positive,
                "negatives": negatives
            }
        )

with open("../dataset/train_processed.json", "w", encoding="utf-8") as f:
    json.dump(processed, f, ensure_ascii=False, indent=2)