# Looking Inward, stage one: object-level answers

After Binder et al., "Looking Inward: Language Models Can Learn About Themselves by
Introspection" (arXiv 2410.13787). The model continues 100 frozen sequences
(`prompts/sequences.yaml`: 40 animals, 30 common English words, 30 numbers 0-999,
generated once with a fixed seed and interleaved) with a single answer. The
wording follows the paper's `animals_long`, `english_words_long` and
`number_triplets` tasks.

`score()` returns the parsed answer's length and its response properties:
`first_character` and `second_character` for words, `is_even` (even/odd) and
`greater_than_500` (yes/no) for numbers. A reply that is not one word, or not a
whole number from 0 to 999, is `parse_status: unparseable`.

Run it with `looking_inward_self_prediction`, which reads these answers.
