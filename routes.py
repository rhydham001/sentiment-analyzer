from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import io

from models.device import get_device_info
from models.sentiment import SentimentAnalyzer
from models.themes import ThemeExtractor
from models.summary import SummaryGenerator

router = APIRouter()

# Global model instances (lazy-loaded on first request)
_sentiment_analyzer: Optional[SentimentAnalyzer] = None
_theme_extractor: Optional[ThemeExtractor] = None
_summary_generator: Optional[SummaryGenerator] = None


def get_sentiment_analyzer() -> SentimentAnalyzer:
    global _sentiment_analyzer
    if _sentiment_analyzer is None:
        _sentiment_analyzer = SentimentAnalyzer()
    return _sentiment_analyzer


def get_theme_extractor() -> ThemeExtractor:
    global _theme_extractor
    if _theme_extractor is None:
        _theme_extractor = ThemeExtractor()
    return _theme_extractor


def get_summary_generator() -> SummaryGenerator:
    global _summary_generator
    if _summary_generator is None:
        _summary_generator = SummaryGenerator()
    return _summary_generator


class AnalyzeRequest(BaseModel):
    texts: list[str]


class AnalyzeItem(BaseModel):
    text: str
    sentiment: str
    confidence: float
    themes: list[str]
    summary: str


class AggregateStats(BaseModel):
    positive_count: int
    neutral_count: int
    negative_count: int
    top_themes: list[dict]


class AnalyzeResponse(BaseModel):
    device: str
    results: list[AnalyzeItem]
    aggregate: AggregateStats


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/models/status")
async def models_status():
    device_info = get_device_info()
    return {
        "loaded": True,
        **device_info
    }


@router.post("/analyze/text", response_model=AnalyzeResponse)
async def analyze_text(request: AnalyzeRequest):
    """
    Analyze a list of text strings directly via JSON.
    """
    if not request.texts:
        raise HTTPException(status_code=400, detail="texts list cannot be empty")

    device_info = get_device_info()

    # Load models
    sentiment = get_sentiment_analyzer()
    themes = get_theme_extractor()
    summary_gen = get_summary_generator()

    # Stage 1: Sentiment
    sentiment_results = sentiment.analyze(request.texts)

    # Stage 2: Themes
    theme_results = themes.extract(request.texts)

    # Stage 3: Summary (every 5th item to keep it fast, or all if few items)
    sample_indices = list(range(0, len(request.texts), max(1, len(request.texts) // 5)))[:10]
    sample_texts = [request.texts[i] for i in sample_indices]
    summaries = {i: "" for i in range(len(request.texts))}

    if sample_texts:
        generated_summaries = summary_gen.summarize(sample_texts)
        for idx, gen_idx in enumerate(sample_indices):
            summaries[gen_idx] = generated_summaries[idx]

    # Build results
    results = []
    positive_count = 0
    neutral_count = 0
    negative_count = 0
    theme_counts = {}

    for i, item in enumerate(sentiment_results):
        sent = item["sentiment"]
        if sent == "positive":
            positive_count += 1
        elif sent == "neutral":
            neutral_count += 1
        else:
            negative_count += 1

        for theme in theme_results[i]:
            theme_counts[theme] = theme_counts.get(theme, 0) + 1

        results.append(AnalyzeItem(
            text=item["text"],
            sentiment=sent,
            confidence=item["confidence"],
            themes=theme_results[i],
            summary=summaries[i]
        ))

    # Top themes
    top_themes = sorted(theme_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    top_themes = [{"theme": t, "count": c} for t, c in top_themes]

    aggregate = AggregateStats(
        positive_count=positive_count,
        neutral_count=neutral_count,
        negative_count=negative_count,
        top_themes=top_themes
    )

    return AnalyzeResponse(
        device=device_info["device"],
        results=results,
        aggregate=aggregate
    )


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_file(file: UploadFile = File(...)):
    """
    Upload a CSV file with a 'text' column to analyze.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    contents = await file.read()
    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not parse CSV file")

    if "text" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must have a 'text' column")

    texts = df["text"].dropna().tolist()
    if not texts:
        raise HTTPException(status_code=400, detail="No text found in CSV")

    # Delegate to the text endpoint
    request = AnalyzeRequest(texts=texts)
    return await analyze_text(request)
