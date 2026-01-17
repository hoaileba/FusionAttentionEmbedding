import json

input_file = "results/results_fusion_512_residual_private_test.json"
output_file = "results/results_fusion_512_residual.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)
processed = []
for item in data:
    relevant_laws = item["relevant_laws"]
    selected_laws = []
    for law in relevant_laws:
        if law not in selected_laws:
            selected_laws.append(law)   
    item["relevant_laws"] = selected_laws[:min(10, len(selected_laws))]
    processed.append({
        "qid": item["id"],
        "question": item["question"],
        "relevant_laws": selected_laws[:min(10, len(selected_laws))]
    })
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(processed, f, ensure_ascii=False, indent=4)