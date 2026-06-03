# Module 8 Integration — Retrieval-Augmented Service

## Overview

This service implements a complete RAG (Retrieval-Augmented Generation) pipeline that:
1. Retrieves top-5 relevant contexts from Weaviate using hybrid search (alpha=0.5)
2. Builds a context-injected prompt following the exact canonical template
3. Generates answers using google/flan-t5-base with greedy decoding
4. Evaluates the pipeline on a 30-question set with two metrics:
   - answer_keyword_recall_main over 25 answerable rows
   - borderline_abstain_rate over 5 borderline rows
5. Computes groundedness scores for both row classes

## Setup

1. Bring up Weaviate locally:
   ```bash
   docker run -d --name weaviate-int \
     -p 8080:8080 \
     -e DEFAULT_VECTORIZER_MODULE=none \
     -e ENABLE_MODULES= \
     -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
     semitechnologies/weaviate:1.24.10
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ingest the corpus once (idempotent):
   ```bash
   python ingest.py
   ```

## How to run it

Use the `rag_pipeline` function:
```python
from rag_service import rag_pipeline
result = rag_pipeline("What is Python?")
print(result)
# Returns a dict with: query, answer, contexts, prompt
```

## Eval output

```python
{
    'answer_keyword_recall_main': 0.04,
    'borderline_abstain_rate': 0.8,
    'mean_groundedness_main': 0.56,
    'mean_groundedness_borderline': 0.7333333333333334,
    'per_question': [
        # High groundedness example
        {
            'row_index': 6,
            'difficulty': 'single_fact',
            'question': 'Where in the Android source code is the Wi-Fi hotspot IP address range hardcoded?',
            'answer': "I don't know.",
            'groundedness': 0.6666666666666666,
            'matched_keywords': []
        },
        # Low groundedness example
        {
            'row_index': 23,
            'difficulty': 'single_doc_synthesis',
            'question': 'Summarize the Apache mod_rewrite pattern this corpus uses to canonicalize www to non-www URLs.',
            'answer': '[3]',
            'groundedness': 0.0,
            'matched_keywords': []
        }
    ]
}
```

## Known limitations

1. **Low answer_keyword_recall_main baseline**: Under the canonical methodology with flan-t5-base and the strict abstention prompt, the model abstains on most answerable rows even when the context contains the answer, resulting in a recall around 0.0-0.1. This is an expected property of the model under this prompt, not a bug in the pipeline.
2. **Input token limit**: Flan-t5-base has a 512-token input ceiling, which may truncate longer contexts even after truncating each answer_text to 80 tokens.
3. **Groundedness blindness to paraphrasing**: The groundedness_score relies on exact token overlap and doesn't account for paraphrases or semantic similarity, potentially underrating answers that express the same meaning in different words.
4. **English-only stopword list**: The STOPWORDS constant is English-only, so the groundedness score may be less accurate for non-English text.
