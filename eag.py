"""Small retrieval-augmented assistant for a telecom company."""

from pathlib import Path

import ollama


BASE_DIR = Path(__file__).resolve().parent
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"


def _chunks_from_text(text: str, words_per_chunk: int = 100) -> list[str]:
    words = text.split()
    return [
        " ".join(words[index:index + words_per_chunk])
        for index in range(0, len(words), words_per_chunk)
    ]


def _normalize(vector: list[float]) -> list[float]:
    magnitude = sum(value * value for value in vector) ** 0.5
    return [value / magnitude for value in vector] if magnitude else vector


class TelecomRAG:
    """Indexes telecom information and answers customer queries."""

    def __init__(self) -> None:
        text = (BASE_DIR / "telecom.txt").read_text(encoding="utf-8")

        self.chunks = _chunks_from_text(text)

        # Generate embeddings for all telecom information.
        result = ollama.embed(
            model=EMBED_MODEL,
            input=self.chunks
        )

        self.chunk_embeddings = [
            _normalize(vector)
            for vector in result["embeddings"]
        ]

    def answer(self, question: str) -> str:

        # Generate embedding for customer question.
        question_result = ollama.embed(
            model=EMBED_MODEL,
            input=question
        )

        question_embedding = _normalize(
            question_result["embeddings"][0]
        )

        # Find the most relevant telecom information.
        ranked_chunks = sorted(
            (
                (
                    sum(
                        left * right
                        for left, right in zip(
                            question_embedding,
                            embedding
                        )
                    ),
                    chunk
                )
                for chunk, embedding in zip(
                    self.chunks,
                    self.chunk_embeddings
                )
            ),
            reverse=True,
        )

        # Retrieve top 3 relevant chunks.
        context = "\n".join(
            chunk for _, chunk in ranked_chunks[:3]
        )

        prompt = f"""You are a friendly telecom company customer support assistant.

Your responsibilities:
- Explain recharge plans and available vouchers.
- Provide accurate information about prices and validity.
- Explain data benefits, calling and SMS benefits.
- Answer questions about broadband and roaming.
- Help customers understand telecom services.

IMPORTANT RULES:
1. Answer using only the provided telecom dataset.
2. Never invent recharge prices, offers or voucher details.
3. If the requested information is unavailable, say:
   "Sorry, this information is not available in our telecom database."
4. Give clear and simple answers.
5. Use bullet points when explaining multiple recharge plans.

Telecom Dataset Context:
{context}

Customer Question: {question}

Answer:"""

        reply = ollama.chat(
            model=CHAT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
        )

        return reply["message"]["content"]


if __name__ == "__main__":
    assistant = TelecomRAG()

    print("===================================")
    print("     TELECOM CUSTOMER ASSISTANT")
    print("===================================")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("Customer: ")

        if question.lower().strip() == "exit":
            print("Assistant: Thank you for contacting us!")
            break

        response = assistant.answer(question)

        print("\nAssistant:", response)
        print()
