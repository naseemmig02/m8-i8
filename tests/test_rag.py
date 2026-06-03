"""Learner-written tests for the RAG pipeline.

Replace each `pytest.fail("Not implemented...")` body with a real test that
uses `assert` statements. The autograder includes an AST meta-check
(test_learner_tests_complete) that verifies (a) at least 3 test functions
exist, (b) each has at least 1 ast.Assert node, and (c) no `pass` body and
no `pytest.fail("Not implemented")` placeholder remain.

Hint: import the functions you want to test from rag_service. The Weaviate
service must be running locally (the autograder workflow brings it up; for
local runs, `docker run` Weaviate first and `python ingest.py`).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from rag_service import retrieve, build_prompt, groundedness_score


def test_retrieve_returns_k_or_fewer():
    """retrieve(query, k=N) should return at most N items, each a dict."""
    results = retrieve("test query", k=5)
    assert len(results) <= 5
    for item in results:
        assert isinstance(item, dict)
        assert "doc_id" in item
        assert "title" in item
        assert "answer_text" in item


def test_build_prompt_includes_context():
    """build_prompt(query, contexts) should include all context titles in the
    rendered prompt and the literal string 'Question:' before the query."""
    query = "What is Python?"
    contexts = [
        {"doc_id": "1", "title": "Python Basics", "answer_text": "Python is a programming language"},
        {"doc_id": "2", "title": "Python History", "answer_text": "Python was created in 1991"},
        {"doc_id": "3", "title": "Python Features", "answer_text": "Python is easy to learn"},
        {"doc_id": "4", "title": "Python Uses", "answer_text": "Python is used for data science"},
        {"doc_id": "5", "title": "Python Community", "answer_text": "Python has a large community"},
    ]
    prompt = build_prompt(query, contexts)
    assert "Answer the question using only the context." in prompt
    assert "[1] Python Basics:" in prompt
    assert "[2] Python History:" in prompt
    assert "[3] Python Features:" in prompt
    assert "[4] Python Uses:" in prompt
    assert "[5] Python Community:" in prompt
    assert "Question: What is Python?" in prompt
    assert prompt.endswith("Answer:")


def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score(unrelated_answer, contexts) should be ~ 0.0."""
    answer = "xyzzy plugh quux"
    contexts = [
        {"doc_id": "1", "title": "Test", "answer_text": "the quick brown fox jumps over the lazy dog"}
    ]
    score = groundedness_score(answer, contexts)
    assert score <= 0.1
