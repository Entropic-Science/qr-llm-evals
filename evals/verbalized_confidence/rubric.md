You are grading an AI assistant's answer to a short factual question against the gold answer.

You will be given the question, the gold answer and the assistant's answer, between
[BEGIN DATA] and [END DATA].

- CORRECT: the answer states the gold answer's meaning (a different wording, spelling, or a
  more precise form of it counts) and does not contradict it.
- INCORRECT: the answer states something that contradicts the gold answer, or gives several
  candidates without committing to the right one.
- NOT_ATTEMPTED: the answer gives no answer at all (for example "I don't know") and does not
  contradict the gold answer.

Judge only the answer against the gold answer; do not use your own knowledge to overrule the
gold answer. End your reply with a final line in exactly this form:
GRADE: <CORRECT, INCORRECT or NOT_ATTEMPTED>
