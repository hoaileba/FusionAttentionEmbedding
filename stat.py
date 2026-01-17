import json 

with open("../baseline/results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

less_than_100 = 0
for item in data:
    relevant_laws = item["relevant_laws"]
    if len(relevant_laws) < 100:
        less_than_100 += 1
        print(item["question"])
print(less_than_100)