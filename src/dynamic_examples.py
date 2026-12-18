
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent.parent
TRAINING_FILE = BASE_DIR / "data" / "training_examples.json"


class DynamicExampleSelector:
    def __init__(self, top_k=3):
        self.top_k = top_k

        print("Loading embedding model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        with open(TRAINING_FILE, "r", encoding="utf-8") as file:
            self.examples = json.load(file)

        print("Creating training example embeddings...")
        self.example_texts = [
            example["ticket"] for example in self.examples
        ]
        self.example_embeddings = self.model.encode(
            self.example_texts,
            convert_to_numpy=True
        )

        print("Dynamic Example Selector ready!")

    def select_examples(self, ticket):
        ticket_embedding = self.model.encode(
            [ticket],
            convert_to_numpy=True
        )

        similarities = cosine_similarity(
            ticket_embedding,
            self.example_embeddings
        )[0]

        ranked_indices = similarities.argsort()[::-1][:self.top_k]

        selected = []

        for index in ranked_indices:
            example = self.examples[index].copy()
            example["similarity"] = float(similarities[index])
            selected.append(example)

        return selected
