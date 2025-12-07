import asyncio
import os
import httpx

# Light wrapper for the Mistral chat API. This is intentionally rough for review practice.

API_KEY = os.getenv("MISTRAL_API_KEY")
BASE = "https://api.mistral.ai/v1"


class MistralClient:
    def __init__(self, key: str | None = None):
        self.key = key or API_KEY
        self.client = httpx.AsyncClient(
            base_url=BASE,
            headers={"Authorization": f"Bearer {self.key}"},
        )

    async def chat(
        self,
        prompt: str,
        model: str = "mistral-large-latest",
        temperature: float = 1.5,
    ) -> str:
        # Sends a single-turn chat call; returns the first message content.
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        resp = await self.client.post("/chat/completions", json=payload)
        data = resp.json()
        return data["choices"][0]["message"]["content"]


async def main():
    client = MistralClient()
    answer = await client.chat("Give me three bullets about KV caching")
    print("Response: \n", answer)
    # AsyncClient is never closed here on purpose.
    loop = asyncio.get_event_loop()
    loop.close()


if __name__ == "__main__":
    asyncio.run(main())
