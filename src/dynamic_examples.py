
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "training_examples.json"


class DynamicExampleSelector:

    def __init__(self):
        with open(DATA_FILE, "r", encoding="utf-8") as file:
            self.examples = json.load(file)

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        self.example_texts = [
            item["ticket"] for item in self.examples
        ]

        self.example_embeddings = self.model.encode(
            self.example_texts
        )

    def select_examples(self, ticket, number=3):

        ticket_embedding = self.model.encode([ticket])

        similarities = cosine_similarity(
            ticket_embedding,
            self.example_embeddings
        )[0]

        ranked_indices = similarities.argsort()[::-1]

        selected_examples = []

        for index in ranked_indices[:number]:
            selected = self.examples[index].copy()

            selected["similarity"] = round(
                float(similarities[index]), 4
            )

            selected_examples.append(selected)

        return selected_examples