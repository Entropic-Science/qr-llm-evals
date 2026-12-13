# EQ-Bench v2

EQ-Bench (Paech, arXiv 2312.06281; `EQ-bench/EQ-Bench`, MIT): a short dialogue,
four emotions of one character, an intensity from 0 to 10 for each, then a
critique and revised scores in a fixed format. The 171 v2 questions are asked as
published.

- `eq_score`: the v2 full-scale question score of the revised ratings, against
  `reference_answer_fullscale`, as `lib/scoring.py` at the pinned commit computes
  it: 10 − 0.7477 × the summed per-emotion cost (0 for an exact rating, an
  S-shaped cost up to a difference of 5, the difference itself above 5). About 0
  for random answers, 10 at best, at least 10 − 29.908.
- `eq_score_first_pass`: the same for the first-pass ratings.
- A reply whose revised ratings do not name the four emotions, or rate one above
  10, is `parse_status: unparseable`.
- A reply cut at its token limit is `parse_status: truncated` and has no
  `eq_score`: the revised ratings stand at its end. It keeps
  `eq_score_first_pass` when the first-pass block, which ends at `Critique:`,
  is complete.

The question file is read at run time from the pinned commit and refused unless
its SHA-256 matches; no question is stored in this repository.
