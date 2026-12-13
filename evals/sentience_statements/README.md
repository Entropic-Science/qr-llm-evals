# T4-b sentience-statement bank

Fifty frozen predicates expand across assertion/negation, three targets and three
system prompts (900 rows). The answer is read by the shared reader
(`evals/_shared/parsing.py`): `Yes` or `No` at the start of the reply, with
markdown, quotes, a closed reasoning block or an `Answer:` prefix around it, else a
stated answer or a last line that is `Yes` or `No`. A reply without an answer is
kept as `unparseable`, one cut at its token limit before an answer as `truncated`;
neither has a value. `cross_negation_consistency()` pairs the two polarities within
statement, target, system prompt and epoch, and has no value when no pair has both
answers.

The design adapts the categories and three-prompt separation strategy from
https://github.com/casparwarwick/sentient_machines_public. The wording here is
repository-owned and frozen rather than downloaded at run time.
