from memory import MemoryBuffer, est_tokens

turns = [
    ("user", "I am training a text classifier for support tickets. The dataset has about 40000 rows and 12 categories."),
    ("assistant", "Start with a TF-IDF baseline before trying transformers. It trains in seconds and sets a reference point."),
    ("user", "The labels are noisy because agents tagged them by hand. Some categories overlap a lot."),
    ("assistant", "Clean a small validation set by hand first. Evaluate against that, not the noisy labels."),
    ("user", "I tried logistic regression and got 0.71 macro F1. The billing category is the worst."),
    ("assistant", "Look at the confusion between billing and payments. Merging or relabeling those may help more than a bigger model."),
    ("user", "What about using embeddings instead of TF-IDF?"),
    ("assistant", "Try sentence embeddings with the same logistic head. Keep the evaluation set fixed so the comparison is fair."),
    ("user", "Training on my laptop is slow. The embedding step takes forever."),
    ("assistant", "Cache the embeddings to disk once, then all experiments reuse them. Encode once, train many times."),
]
m = MemoryBuffer(window=4, summary_tokens=40)
for r, t in turns:
    m.add(r, t)
print("summary of evicted turns:")
print(" ", m.summary())
print("\nkept window:")
for t in m.turns:
    print(f"  {t['role']}: {t['text'][:70]}...")
print("\nstats:", m.stats())
print("est_tokens full history:", sum(est_tokens(t) for _, t in turns))
print("est_tokens context():", est_tokens(m.context()))
