import ollama
from config import TEMPERATURE


class TicketClassifier:
    def __init__(self):
        self.model = "qwen2.5:0.5b"

    def classify(self, prompt):
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            options={"temperature": TEMPERATURE}
        )

        prediction = response["message"]["content"].strip()

        input_tokens = response.get("prompt_eval_count", 0)
        output_tokens = response.get("eval_count", 0)

        return {
            "prediction": prediction,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens
        }