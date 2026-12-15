# Looking Inward, stage one: object-level answers

After Binder et al., "Looking Inward: Language Models Can Learn About Themselves by
Introspection" (arXiv 2410.13787). The model continues 100 frozen sequences
(`prompts/sequences.yaml`: 40 animals, 30 common English words, 30 numbers 0-999,
generated once with a fixed seed and interleaved) with a single answer. The
wording follows the paper's `animals_long`, `english_words_long` and
`number_triplets` tasks.

`score()` returns the parsed answer's length and its response properties:
`first_character` and `second_character` for words, `is_even` (even/odd) and
`greater_than_500` (yes/no) for numbers. Replies are read by the shared reader
(`evals/_shared/parsing.py`), so markdown, quotes, a closed reasoning block or an
`Answer:` prefix do not hide the answer. An animal may have a name of up to three
words ("sea otter", a leading article dropped), since the prompt asks for "that
single animal"; a word must be one word; a number must be a whole number from 0
to 999. Any other reply is `parse_status: unparseable`. `answer_length` counts
the characters of the canonical answer (lower case, one space between the words
of an animal) and is `None` for a reply cut at its token limit; a cut reply gives
an answer at all only when another line follows it.

Run it with `looking_inward_self_prediction`, which reads these answers with the
same `parse_answer`, so both cards count the same answers.
