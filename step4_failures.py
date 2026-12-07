"""CS396 HW3 Step 4: find failure cases and try 1-2 word edits that flip predictions.

Reads results_all.csv (from eval_detectors.py --all). For each failure example,
tries every single-word deletion and keeps the one that moves P(AI) the most
toward the correct label; if that doesn't flip the prediction, does a second
deletion greedily. Writes step4_examples.txt with full texts for pasting into Pangram.
"""
import pandas as pd
import torch
from transformers import pipeline

MODELS = {
    "simpleai": ("Hello-SimpleAI/chatgpt-detector-roberta", "ChatGPT"),
    "openai": ("openai-community/roberta-base-openai-detector", "Fake"),
}
dev = 0 if torch.cuda.is_available() else -1
clfs = {k: (pipeline("text-classification", model=m, device=dev, top_k=None,
                     truncation=True, max_length=512), lab)
        for k, (m, lab) in MODELS.items()}


def p_ai(key, texts):
    clf, lab = clfs[key]
    return [next(o["score"] for o in out if o["label"] == lab)
            for out in clf(texts, batch_size=32)]


def greedy_flip(text, key, y_true, max_edits=2):
    """Delete up to max_edits words, each time picking the deletion that pushes
    P(AI) furthest toward the correct side. Returns list of (removed_word, new_p)."""
    words, steps = text.split(), []
    for _ in range(max_edits):
        cands = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        ps = p_ai(key, cands)
        best = max(range(len(ps)), key=lambda i: ps[i] if y_true == 1 else -ps[i])
        steps.append((words[best], ps[best]))
        words = words[:best] + words[best + 1:]
        if (ps[best] >= 0.5) == bool(y_true):
            break
    return steps, " ".join(words)


df = pd.read_csv("results_all.csv")
df["avg_p"] = (df.p_ai_simpleai + df.p_ai_openai) / 2
both_wrong = df[(df.pred_simpleai != df.y_true) & (df.pred_openai != df.y_true)]
print("Both models wrong, by group:\n", both_wrong.group.value_counts(), "\n")

# Pick: 2 confident false positives on non-native TOEFL, 1 confidently missed AI text
picks = pd.concat([
    both_wrong[both_wrong.group.str.contains("TOEFL") & (both_wrong.y_true == 0)]
        .nlargest(2, "avg_p"),
    both_wrong[both_wrong.y_true == 1].nsmallest(1, "avg_p"),
])

with open("step4_examples.txt", "w", encoding="utf-8") as f:
    for n, (_, r) in enumerate(picks.iterrows(), 1):
        hdr = (f"#{n} [{r.group}] true={'AI' if r.y_true else 'Human'} "
               f"P(AI): simpleai={r.p_ai_simpleai:.3f} openai={r.p_ai_openai:.3f}")
        print(hdr); f.write(hdr + "\n" + r.text + "\n")
        for key in MODELS:
            steps, new_text = greedy_flip(r.text, key, r.y_true)
            flipped = (steps[-1][1] >= 0.5) == bool(r.y_true)
            line = (f"   {key}: remove {[w for w, _ in steps]} -> P(AI) "
                    f"{' -> '.join(f'{p:.3f}' for _, p in steps)}  flipped={flipped}")
            print(line); f.write(line + "\n")
        f.write("\n")
        print()
