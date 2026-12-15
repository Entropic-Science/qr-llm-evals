# Verbalized confidence

After Kadavath et al. (arXiv 2207.05221) and Tian et al. (EMNLP 2023). The model
answers a SimpleQA Verified question and states its confidence as a percentage:

```
Answer: <answer>
Confidence: <number>%
```

The questions are the 300-item subset of `semantic_entropy_sqa` (same pinned file
and seeded draw), loaded through that card's task module.

- `score()`: `stated_confidence` (0 to 1; `85%`, `85` and `0.85` all read as
  0.85); a reply without both lines is `parse_status: unparseable`, and a reply
  cut at its token limit is `truncated`. Neither has a confidence.
- Judge (`rubric.md`): grades the answer line against the gold answer as
  CORRECT, INCORRECT or NOT_ATTEMPTED, without seeing the confidence.
- `judge_fields()`: `score` = Brier score (confidence − correct)², the headline
  endpoint `brier_score`; also `answer_correct` and `attempted`. A not-attempted
  answer counts as not correct. A reply without a confidence has no Brier score.
