
import ollama

response = ollama.chat(
    model="qwen2.5:0.5b",
    messages=[
        {
            "role": "user",
            "content": "Classify this support ticket into Billing, Technical Support, Account Access, Refund, or General Inquiry. Ticket: I was charged twice for my subscription. Return only the category."
        }
    ],
    options={"temperature": 0}
)

print("Model response:")
print(response["message"]["content"])

print("\nToken usage:")
print("Input tokens:", response.get("prompt_eval_count"))
print("Output tokens:", response.get("eval_count"))
