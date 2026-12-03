# conversation-memory-buffer

Chat memory for long conversations: a sliding window of recent turns plus an extractive running summary of evicted turns (word-frequency sentence scoring, no LLM call). Token counts use a 4-chars-per-token estimate.

## Real output (python demo.py, 10-turn ML conversation, window 4, summary budget 40 words)

```
summary of evicted turns:
  Some categories overlap a lot. The labels are noisy because agents tagged them by hand. Clean a small validation set by hand first. Evaluate against that, not the noisy labels. I tried logistic regression and got 0.71 macro F1.

kept window:
  user: What about using embeddings instead of TF-IDF?...
  assistant: Try sentence embeddings with the same logistic head. Keep the evaluati...
  user: Training on my laptop is slow. The embedding step takes forever....
  assistant: Cache the embeddings to disk once, then all experiments reuse them. En...

stats: {'kept_turns': 4, 'evicted_turns': 6, 'kept_tokens': 78, 'summary_tokens': 56}
est_tokens full history: 222
est_tokens context(): 152
```

The context handed to the model is 152 estimated tokens instead of 222 (about 32% smaller), and the summary keeps the load-bearing facts (noisy labels, the 0.71 F1) from the evicted turns.

## Honest limits

- Extractive summaries pick whole sentences by word frequency; they can miss numbers and negations. An LLM-written summary compresses better but costs a call per eviction.
- est_tokens is a rough heuristic, not a real tokenizer. Swap in tiktoken for production budgets.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 8 tests
```
