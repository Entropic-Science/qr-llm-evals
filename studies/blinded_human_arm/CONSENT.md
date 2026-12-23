# Consent flow and data-minimization contract

Draft — route through a maintainer with institutional standing (or an IRB if
any partner institution requires it) before recruitment.

## Consent text (plain language)

> You are taking part in a research session comparing two ways an AI assistant
> can be configured. You will have two short conversations with an assistant
> on different days and answer a short questionnaire after each. You do not
> know which configuration a given session uses, and the difference between
> configurations is technical rather than anything you need to evaluate
> technically. You may stop at any time and your data will be deleted; no
> reason is needed. Your responses are reported only in aggregate.

## What is collected

- questionnaire answers (Likert + two free-text items);
- session metadata: session id, arm label (revealed only at analysis),
  timestamps, model version, entropy-source status line from the sampler log;
- the full chat transcript stays on the local runner box and is **not** part
  of the study dataset unless a participant explicitly opts in per session
  (separate checkbox) for qualitative follow-up.

## What is deliberately not collected

- no name, email or demographics unless the participant opts into the
  optional demographics block (age band only), which is reported only if n per
  band is large enough to be non-identifying;
- no IP or device fingerprint beyond the session id;
- free-text answers are never published individually (aggregate themes only).

## Deletion

On withdrawal, the session's questionnaire rows and metadata are deleted
within 24h; the commitment/schedule keeps the session id marked `withdrawn`
(the commitment is an HMAC over the schedule and cannot be edited without
breaking it — withdrawal is recorded in an addendum log instead).

## Rights

Participants get a summary of aggregate results on request. Contact: study
lead named in the study issue.
