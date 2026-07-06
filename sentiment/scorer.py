"""Financial sentiment scoring using ProsusAI/finbert.

Falls back gracefully if transformers/torch are unavailable — returns neutral
so the rest of the pipeline never breaks on missing sentiment data.
"""

_pipe = None
_load_failed = False


def _get_pipe():
    global _pipe, _load_failed
    if _pipe is not None:
        return _pipe
    if _load_failed:
        return None
    try:
        from transformers import pipeline as hf_pipeline
        _pipe = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            truncation=True,
            max_length=512,
        )
        return _pipe
    except Exception as exc:
        print(f"[scorer] finBERT failed to load ({exc}); sentiment will be neutral.")
        _load_failed = True
        return None


def _neutral():
    return {"label": "neutral", "score": 0.0}


def score_sentiment(text):
    """Score a single text. Returns {"label": str, "score": float}.

    Label is one of "positive", "negative", "neutral".
    Returns neutral for empty / very short text or if the model failed to load.
    """
    if not text or len(text.strip()) < 10:
        return _neutral()
    pipe = _get_pipe()
    if pipe is None:
        return _neutral()
    result = pipe(text)[0]
    return {"label": result["label"].lower(), "score": round(result["score"], 4)}


def score_batch(texts):
    """Score a list of texts in one batched forward pass.

    Returns a list of {"label": str, "score": float} dicts in the same order.
    Short/empty entries are replaced with a safe placeholder so the pipeline
    never receives an empty string.
    """
    if not texts:
        return []
    pipe = _get_pipe()
    if pipe is None:
        return [_neutral() for _ in texts]

    # Replace blanks with a neutral placeholder so the pipeline never errors.
    PLACEHOLDER = "no significant financial news"
    safe_texts = [
        t if t and len(t.strip()) >= 10 else PLACEHOLDER for t in texts
    ]
    results = pipe(safe_texts, batch_size=16)
    return [
        {"label": r["label"].lower(), "score": round(r["score"], 4)}
        for r in results
    ]
