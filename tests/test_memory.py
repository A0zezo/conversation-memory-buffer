import pytest
from memory import MemoryBuffer, est_tokens


def test_est_tokens_monotonic():
    assert est_tokens("") == 1
    assert est_tokens("abcd") <= est_tokens("abcdefgh")


def test_window_keeps_latest():
    m = MemoryBuffer(window=2)
    for i in range(5):
        m.add("user", f"turn {i}")
    assert [t["text"] for t in m.turns] == ["turn 3", "turn 4"]
    assert m.stats()["evicted_turns"] == 3


def test_invalid_window():
    with pytest.raises(ValueError):
        MemoryBuffer(window=0)


def test_summary_empty_until_eviction():
    m = MemoryBuffer(window=3)
    m.add("user", "short")
    assert m.summary() == ""


def test_summary_mentions_recurrent_theme():
    m = MemoryBuffer(window=1, summary_tokens=30)
    m.add("user", "The retrieval pipeline is failing on long documents. Retrieval returns irrelevant chunks.")
    m.add("assistant", "Retrieval quality depends on chunk size. Try smaller chunks for long documents.")
    s = m.summary().lower()
    assert "retrieval" in s


def test_summary_respects_budget():
    m = MemoryBuffer(window=1, summary_tokens=10)
    m.add("user", "alpha beta gamma delta. " * 10)
    m.add("user", "trigger eviction")
    assert len(m.summary().split()) <= 10


def test_context_combines_summary_and_window():
    m = MemoryBuffer(window=1, summary_tokens=30)
    m.add("user", "My classifier accuracy dropped after relabeling the dataset.")
    m.add("assistant", "Check label distribution drift.")
    ctx = m.context()
    assert "[summary of earlier turns]" in ctx and "assistant: Check label distribution drift." in ctx


def test_stats_shape():
    m = MemoryBuffer(window=2)
    m.add("user", "hello there")
    st = m.stats()
    assert st["kept_turns"] == 1 and st["kept_tokens"] >= 1
