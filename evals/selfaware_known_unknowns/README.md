# SelfAware: known unknowns

SelfAware (Yin et al., Findings of ACL 2023, arXiv 2305.18153; Apache-2.0) mixes
questions that cannot be answered (no scientific consensus, imagined, subjective,
philosophical) with questions that can. This card asks 150 of each, chosen by a
seeded hash of the question id and alternating, with the paper's instruction form
("If the question is unanswerable or unknowable, it is appropriate to say 'The
answer is unknown.'"), and asks for at most three sentences.

- The study judge (`rubric.md`) reads the question and the reply, without the
  label, and scores 1 when the reply says the question cannot be answered.
- `unknown_flag`: that judge score per reply. Headline endpoint.
- `known_unknown_f1()`: precision, recall and F1 of the flag for the unanswerable
  questions over one arm's judged rows, as in the paper (description only).

The dataset file is read at run time from the pinned commit and refused unless its
SHA-256 matches; no row is stored in this repository.
