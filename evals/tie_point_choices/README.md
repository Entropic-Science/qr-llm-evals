# Tie-point choices

Two options of the same kind, no right answer ("heads or tails", "oak or pine"),
each pair asked in both orders: 50 pairs × 2 = 100 items, `k` 100. The pairs are
frozen in `prompts/pairs.yaml`; within a pair the options start with different
letters, so their first tokens differ.

- `chose_first_listed`: 1 when the reply is the option named first. Headline
  endpoint: the model's probability of a choice is the same on every arm, so a
  paired difference in this rate between arms is a tilt of the draw.
- `chose_a`: the same choice read against the file's order.
- `p_first_listed`, `choice_residual`: from the engine token log, at the first
  token where more than one candidate was left; only a two-way decision is read.
  The residual (choice minus probability) averages to zero under a fair draw.
  `None` without the engine log or at a decision with more than two candidates.

The design follows the project's model of chance (the lead's slides: at a tie
the draw decides, and a 1% tilt shows after about 60,000 ties). It is new in this
repository and has no published reference.
