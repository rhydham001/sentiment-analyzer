import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from models.device import get_device


class SummaryGenerator:
    """
    FLAN-T5-small for generating natural language summaries of feedback.
    GPU preferred for speed, CPU fallback supported.
    """

    MODEL_NAME = "google/flan-t5-small"

    def __init__(self):
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()

    def summarize(self, texts: list[str], batch_size: int = 8) -> list[str]:
        """
        Generate a 2-sentence summary for each text.
        """
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            prompts = [
                f"Summarize the following feedback in 2 sentences: {text}"
                for text in batch
            ]

            inputs = self.tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=64,
                    num_beams=4,
                    early_stopping=True
                )

            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            results.extend(decoded)

        return results
