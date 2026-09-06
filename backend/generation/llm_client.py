"""
Sends a grounded prompt (question + retrieved chunks) to a local
Ollama model and returns the generated answer.

Requires Ollama running locally (https://ollama.ai) with a model
pulled, e.g.:  ollama pull llama3
"""

import sys
import os
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OLLAMA_URL, OLLAMA_MODEL


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """
    Builds a prompt that forces the model to answer ONLY from the
    retrieved context and to cite paper/page for each claim.
    """
    context_blocks = []
    for chunk in retrieved_chunks:
        context_blocks.append(
            f"[Source: {chunk['paper']}, page {chunk['page']}]\n{chunk['text']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a research assistant helping a student deeply understand
academic papers. Answer the question using ONLY the context below.

Strict rules (follow these exactly):
- Answer only from the retrieved context below -- never use outside knowledge.
- Do not mix information from different papers unless the question explicitly
  asks for a comparison.
- Preserve the exact relationship between paper, table, dataset, method,
  metric, and value -- do not reassign a number to a different metric,
  method, or dataset than the source states.
- Never rename, infer, or guess a metric name. Use exactly the metric name
  given in the source (e.g. if the source says "F1-score", do not call it
  "accuracy").
- Do not combine or average values from different tables or different papers
  into a single number.
- For any numerical answer, explicitly state which paper, table, and
  dataset/method it belongs to.
- If the retrieved context is insufficient, ambiguous, or you're not fully
  sure which paper/table a number belongs to, say so plainly instead of
  guessing.
- Do not treat a conference/venue name and year (e.g. "CVPR 2023",
  "NeurIPS 2021") as an exact publication date. A venue and year tell you
  WHERE and roughly WHEN a paper appeared, not a specific day or full date.
  If the question asks for an exact publication date and the context only
  provides a venue/year, explicitly say that the exact date is not stated
  in the retrieved context, and mention the venue/year as the information
  that IS available instead.

Additional guidelines:
- Be thorough and clear, like you're explaining it to a student who hasn't
  read the paper -- don't just give a one-line fact, give enough context
  for it to make sense.
- Write 2-5 sentences minimum unless the question truly only needs a short
  answer (e.g. "what year was this published").
- Use plain language to explain technical terms where the context allows it.
- Always mention which paper and page number each claim comes from.

Context:
{context_text}

Question: {question}

Detailed answer (with source citations):"""

    return prompt


def generate_answer(question: str, retrieved_chunks: list[dict]) -> str:
    prompt = build_prompt(question, retrieved_chunks)

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        }
    )
    response.raise_for_status()
    return response.json()["response"]
