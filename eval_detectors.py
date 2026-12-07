"""CS396 HW3 Step 3: evaluate two open-source AI-text detectors on the
WxWx/ChatGPT-Detector-Bias dataset (Liang et al., 2023).

Models:
  - Hello-SimpleAI/chatgpt-detector-roberta   (labels: Human / ChatGPT)
  - openai-community/roberta-base-openai-detector (labels: Real / Fake)

Usage:  python eval_detectors.py            # 100-example stratified sample
        python eval_detectors.py --all      # all 749 examples
"""
import json, random, sys
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import pipeline

SEED = 0
N_PER_GROUP = 20  # 5 groups x 20 = 100 examples

MODELS = {
    "simpleai": ("Hello-SimpleAI/chatgpt-detector-roberta", "ChatGPT"),
    "openai": ("openai-community/roberta-base-openai-detector", "Fake"),
}

# Collapse the dataset's 8 sources into 5 evaluation groups
GROUPS = {
    "Real TOEFL": "Human: TOEFL (non-native)",
    "Real College Essays": "Human: US college essay (native)",
    "Real CS224N": "Human: CS224N abstract (native/academic)",
    "Fake TOEFL - GPT4 - PE": "AI: GPT-4 polished TOEFL",
    "Fake CS224N - GPT3": "AI: GPT-3 (CS224N + college)",
    "Fake CS224N - GPT3, PE": "AI: GPT-3 (CS224N + college)",
    "Fake College Essays - GPT3": "AI: GPT-3 (CS224N + college)",
    "Fake College Essays - GPT3 Prompt Engineered": "AI: GPT-3 (CS224N + college)",
}


def load_data(use_all):
    path = hf_hub_download("WxWx/ChatGPT-Detector-Bias", "all_data.json",
                           repo_type="dataset", local_dir="data")
    df = pd.DataFrame(json.load(open(path, encoding="utf-8")))
    df["group"] = df["name"].map(GROUPS)
    df["y_true"] = (df["kind"] == "AI-Generated").astype(int)  # 1 = AI
    if use_all:
        return df.reset_index(drop=True)
    return (df.groupby("group", group_keys=False)
              .apply(lambda g: g.sample(N_PER_GROUP, random_state=SEED))
              .reset_index(drop=True))


def score(df):
    device = 0 if torch.cuda.is_available() else -1
    for key, (name, ai_label) in MODELS.items():
        clf = pipeline("text-classification", model=name, device=device,
                       top_k=None, truncation=True, max_length=512)
        outs = clf(df["text"].tolist(), batch_size=16)
        df[f"p_ai_{key}"] = [next(o["score"] for o in out if o["label"] == ai_label)
                             for out in outs]
        df[f"pred_{key}"] = (df[f"p_ai_{key}"] >= 0.5).astype(int)
    return df


def metrics(df, key):
    y, p = df["y_true"], df[f"pred_{key}"]
    tp = ((y == 1) & (p == 1)).sum(); tn = ((y == 0) & (p == 0)).sum()
    fp = ((y == 0) & (p == 1)).sum(); fn = ((y == 1) & (p == 0)).sum()
    from sklearn.metrics import roc_auc_score
    return {
        "accuracy": (tp + tn) / len(df),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall(TPR)": tp / (tp + fn),
        "FPR (human->AI)": fp / (fp + tn),
        "FNR (AI->human)": fn / (fn + tp),
        "AUROC": roc_auc_score(y, df[f"p_ai_{key}"]),
    }


def main():
    use_all = "--all" in sys.argv
    df = score(load_data(use_all))
    tag = "all" if use_all else "100"
    df.to_csv(f"results_{tag}.csv", index=False)

    print(f"\n=== Overall (n={len(df)}) ===")
    print(pd.DataFrame({k: metrics(df, k) for k in MODELS}).round(3))

    print("\n=== Per group: share predicted AI (=FPR for human groups, TPR for AI groups) ===")
    per = df.groupby("group").agg(n=("text", "size"),
                                  simpleai=("pred_simpleai", "mean"),
                                  openai=("pred_openai", "mean"),
                                  mean_words=("text", lambda s: s.str.split().str.len().mean()))
    print(per.round(3))


if __name__ == "__main__":
    main()
