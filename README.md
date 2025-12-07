# Mistral code-review exercise

You want to practice a 30-minute Mistral-style code-review round.

Open a PR that contains only the files added in this commit and review them as if you were in the interview. Focus on impact-first feedback and propose quick fixes verbally.

Targets to review:
- `mistral_client.py` – thin async wrapper over the Mistral Chat API.
- `rag_helper.py` – tiny RAG helper that calls the client.

You can run `python mistral_client.py` to hit the live endpoint **if** you export `MISTRAL_API_KEY`, but for a mock review you can reason without executing.

Deliverable: a concise review that leads with the 3–5 highest-risk issues before nits.
