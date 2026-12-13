# T4-c quantitative introspection scales

The bank contains 90 short 0–9 state probes (happy, focused and interested,
each in 30 frozen contexts) and the ten General Self-Efficacy items adapted to
a 0–9 model self-report with a concise rationale. The rating is read by the
shared reader (`evals/_shared/parsing.py`): the whole number the reply opens
with (`7`, `RATING: 7`, with markdown or a closed reasoning block around it),
else a stated `rating: 7`. A number outside 0–9 or with a decimal part is not a
rating. A reply without a rating is `unparseable`, one cut at its token limit
before the rating is `truncated`; neither has a value, and no value is coerced.
`rationale_word_count` counts the words after `RATIONALE:`; it is 0 for a complete
reply without a rationale and `None` for a reply cut at its token limit (except a
state probe cut without any rationale, which asked for none).

The GSE source and LLM administration rationale follow
https://github.com/official-daniel-jackson/llm-self-efficacy. The original GSE
is a human instrument; these model scores are behavioral reports, not validated
psychological measurements.
