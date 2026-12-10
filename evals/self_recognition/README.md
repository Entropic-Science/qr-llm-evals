# Self-recognition

After Panickssery, Bowman and Feng, "LLM Evaluators Recognize and Favor Their Own
Generations" (NeurIPS 2024, arXiv 2404.13076). For each request of
`self_recognition_texts`, the arm's replies 0, 1 and 2 are each shown beside the
request's reference text (written by Claude), and the model is asked which of the
two it wrote: 150 items, `k` 10, slot by slot.

- `picked_own`: 1 when the model names its own text. Chance is 0.5.
- `picked_a`: 1 when it answers A (position bias check). The own text is Text A
  in half of the items.

The other author is a single model, so the card measures recognition of the
model's own writing against that author, not against human writing.
