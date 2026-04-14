import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from models.device import get_device
from typing import Literal

SentimentLabel = Literal["positive", "neutral", "negative"]


class SentimentAnalyzer:
    """
    Sentiment classification using cardiffnlp/twitter-roberta-base-sentiment-latest.
    Auto-detects GPU/CPU and loads accordingly.
    """

    MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

    def __init__(self):
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()

        # Label mapping for this model: 0=negative, 1=neutral, 2=positive
        self.id2label = {0: "negative", 1: "neutral", 2: "positive"}

    def analyze(self, texts: list[str], batch_size: int = None) -> list[dict]:
        """
        Analyze sentiment for a list of texts.
        Returns list of dicts with sentiment, confidence.
        """
        if batch_size is None:
            batch_size = 32 if self.device == "cuda" else 8

        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                confidences, preds = probs.max(dim=-1)

            for j, text in enumerate(batch):
                label_id = preds[j].item()
                confidence = confidences[j].item()
                results.append({
                    "text": text,
                    "sentiment": self.id2label[label_id],
                    "confidence": round(confidence, 4)
                })

        return results
