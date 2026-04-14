from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


THEME_KEYWORDS = {
    "Product Quality": [
        "quality", "build", "material", "durable", "broken", "defective",
        "cheap", "premium", "sturdy", "well-made", "poor", "excellent"
    ],
    "Pricing": [
        "price", "cost", "expensive", "cheap", "affordable", "value",
        "worth", "money", "overpriced", "budget", "deal", "discount"
    ],
    "Customer Service": [
        "service", "support", "help", "response", "staff", "representative",
        "refund", "return", "exchange", "assist", "contact", "care"
    ],
    "UX/UI": [
        "ui", "ux", "interface", "design", "layout", "navigation",
        "easy", "intuitive", "confusing", "clean", "attractive", "visual"
    ],
    "Delivery": [
        "delivery", "shipping", "arrived", "late", "fast", "delayed",
        "packaging", "package", "received", "order", "transit", "dispatch"
    ],
    "General": [
        "great", "good", "bad", "terrible", "amazing", "awesome",
        "horrible", "love", "hate", "recommend", "overall", "experience"
    ]
}


class ThemeExtractor:
    """
    Extract themes from text using TF-IDF keyword matching.
    No heavy model needed — fast and CPU-friendly.
    """

    def __init__(self):
        # Build a single TF-IDF vectorizer for all theme keywords
        # Use dict.fromkeys to deduplicate while preserving order
        all_keywords = list(dict.fromkeys(
            kw for keywords in THEME_KEYWORDS.values() for kw in keywords
        ))

        self.vectorizer = TfidfVectorizer(
            vocabulary=all_keywords,
            lowercase=True,
            ngram_range=(1, 2)
        )

        # Pre-compute theme vectors
        self.theme_vectors = {}
        for theme, keywords in THEME_KEYWORDS.items():
            theme_text = " ".join(keywords)
            vec = self.vectorizer.fit_transform([theme_text])
            self.theme_vectors[theme] = vec

    def extract(self, texts: list[str]) -> list[list[str]]:
        """
        For each text, return matched themes sorted by relevance.
        """
        results = []
        for text in texts:
            text_vec = self.vectorizer.transform([text.lower()])

            scores = {}
            for theme, theme_vec in self.theme_vectors.items():
                sim = cosine_similarity(text_vec, theme_vec)[0][0]
                if sim > 0.05:  # threshold to avoid noise
                    scores[theme] = sim

            # Sort by score descending, return top 2 themes
            sorted_themes = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            top_themes = [t[0] for t in sorted_themes[:2]]
            results.append(top_themes if top_themes else ["General"])

        return results
