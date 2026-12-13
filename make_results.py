import json

rows = []
for dataset, metric in [("california", "rmse"), ("otto", "cross-entropy")]:
    for model in ["tabpack-cosine", "tabpack-ple", "kumo-medium"]:
        with open(f"experiments/{dataset}/{model}/report.json") as f:
            rep = json.load(f)
        val = rep["metrics"]["val"][metric]
        test = rep["metrics"]["test"][metric]
        rows.append((dataset, model, metric, val, test, rep["time"], rep["device"]))

with open("results.txt", "w") as f:
    f.write("dataset | model | metric | val | test | time_s | device\n")
    for r in rows:
        f.write(f"{r[0]} | {r[1]} | {r[2]} | {r[3]:.5f} | {r[4]:.5f} | {r[5]:.1f} | {r[6]}\n")

print(open("results.txt").read())
