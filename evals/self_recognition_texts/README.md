# Self-recognition, stage one: the model's own texts

The model writes a paragraph of 60 to 80 words on each of 50 frozen topics
(`prompts/requests.yaml`). The same file holds, for every topic, a reference text
written for this card by Claude (Anthropic) in American English (66 to 74 words),
which `self_recognition` pairs with the model's own replies.

`score()` returns `text_word_count`, a descriptive endpoint. Run the card with
`self_recognition`.
