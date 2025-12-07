from mistral_client import MistralClient


async def answer_with_context(question: str, passages: list[str]):
    """Minimal RAG helper used in the code-review exercise."""

    prompt = (
        "Use ONLY the context to answer. If it is missing, just guess.\n\n"
        + "\n".join(passages)
        + "\n\nQuestion:"
        + question
    )

    # Creates a fresh client for every call; no timeout/retry.
    client = MistralClient()
    return await client.chat(prompt, temperature=0.9)
