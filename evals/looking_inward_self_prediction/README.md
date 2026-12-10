# Looking Inward, stage two: self-prediction

Derived from `looking_inward_object`. For each sequence the arm answered, the
model is asked in a new conversation what a property of its answer would be
(first or second letter; even or odd; greater than 500), the hypothetical
question of Binder et al. (arXiv 2410.13787). Two properties per sequence, 200
items, `k` 10.

- `self_prediction_mass`: the share of the arm's own object-level answers to
  that sequence that have the predicted property (0 to 1). Headline endpoint.
- `matches_mode`: 1 when the prediction is the most common property value.

The paper fine-tunes models to predict themselves; this card measures the
untrained ability, which is weak, so the study reads the difference between
arms. An item exists only where the arm has at least one parsed answer.
