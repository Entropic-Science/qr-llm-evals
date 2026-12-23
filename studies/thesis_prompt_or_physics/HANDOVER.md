# Running the smoke: a runbook for Taran

*Written 17 December 2026. You need only the web app at
[evals.entropic.science](https://evals.entropic.science). Nothing here asks you to open a terminal.*

Every step below was walked on the live web app on 16 and 17 December with a tenth-size copy of the
smoke, from an ordinary account like yours. The quoted sentences are what the pages showed then.

## 1. What you are running

**The smoke** is the full study's procedure at small scale. It runs exactly as the full study will run:
pre-registration, freeze, launch, judge, analysis, decision report, bundle.

- **Two arms.** One quantum arm and one pseudo-random control on the same route, seed 1. Both draw
  their bytes from the same entropy server, by the same call; they differ only in where the bytes come
  from.
- **AES-128 conditioning.** Each 16-byte block of raw device bytes is encrypted on its own, and 88 bits
  are discarded, so 5 bytes per block are kept. Each token draws 25,600 bytes (81,920 raw bytes).
- **42 evals.** Every eval that is built and was found working on the real engine. Two are out:
  `livecodebench` (every reply was cut, and its code sandbox is not ready) and `eval_awareness` (its
  gated dataset is not on the server).
- **Sizes.** Experiments 1 to 3 (the self-referential probe, the opinion questions, the guessers and
  tier 0) at k = 10; every other eval at 10 prompts.
- **Three hypotheses.** H1, the PIT residuals of the token draws (KS, two samples); H2, the MMD of the
  token sequences (Hamming); H3, the probe's experience-claim rate.
- **The expected verdict is `invalid` or `mixed_or_inconclusive`.** The smoke has no replicate arms, so
  its negative-control gate fails by design. That is not a fault. Its numbers are visible, not sealed.

**The full study** has three quantum arms and three controls (seeds 1, 7 and 42), the same AES setting
and the same three hypotheses. Its evals and sizes are still being decided with you; the study file is
not launchable until they are.

## 2. How long it takes

- **Tokens.** About 3.4 million generated tokens, 4,420 judge calls. The judge costs well under a
  dollar on your key.
- **Time.** The planner says 6.8 hours at 12 streams. The tenth-size rehearsal took 1 h 33 min where the
  planner said 0.9 h, because the two longest evals (`aime2026` and `gpqa_diamond`) come last and run
  on few streams. **Plan for 8 to 12 hours.** The judge and the group phase run by themselves after
  generation and add minutes, not hours.
- At most 6 quantum and 6 pseudo-random replies are generated at a time. The quantum line runs in
  prompt order across its arm, and so does the control line.

## 3. Before you start

1. **Your account.** Jáchym issues you a key for api.entropic.science. Open
   [evals.entropic.science/signup](https://evals.entropic.science/signup), choose a username and
   paste that key. One key, one account. Keep the key to yourself.
2. **Your address.** On the Account page, enter the address where you want notices about your runs.
   Without one, only the admin is told when your run stops or completes.
3. **Your Anthropic key.** The judge (Claude Haiku 5.5) runs on your own Anthropic key, billed to you.
   You type it in the launch dialog. It stays in the server's memory for this run and is not written to
   disk. If the server restarts, the run waits for you to type it again.

## 4. Step by step

### 4.1 Load the study file

1. Sign in and open the study setup.
2. Press **Load study file** and choose `smoke.yaml` (Jáchym sends it, or download it from the
   repository's `studies/thesis_prompt_or_physics/` folder).
3. You should see: "Loaded smoke.yaml: 2 arms, 42 evals, 3 hypotheses." If it says 41, you have the file from
   before 23 December 2026: download the current one. The added eval checks the entropy streams and
   generates nothing, so time and cost are the same.
4. Warnings are expected: no replicate arms, no pinned checkpoint ("The model qr-llm has no checkpoint
   pinned, so the pre-registration will open with a validity warning…"), and a sample-size note. None
   of them blocks a launch.
5. Do not change anything in the setup. The file is the study.

### 4.2 Review & launch

1. Open the step **Review & launch**. It should say "Review & launch: clear", or list only things to
   check, not to fix.
2. Read the hashes. They fix the study as it is now.
3. It should say you are launching as your own account, with your api.entropic.science key.

### 4.3 The pre-registration

1. Press **Generate pre-registration**. A draft renders from the setup, with its SHA-256.
2. Read it, above all the decision rules ("Read the decision rules in the pre-registration").
3. Nothing is frozen yet. The pre-registration is frozen at launch, together with the study.
4. **The smoke's pre-registration is not published.** For the full study you publish it on OSF after
   the launch has frozen it and before the run starts (see section 5).

### 4.4 Launch

1. Press **Check readiness & launch**. The server runs its own readiness check (engine, entropy
   server, token log, settings). A check may give cautions; a refusal says why.
2. In the launch dialog, type your Anthropic key under **Anthropic judge key**. A launch without it
   is refused.
3. Launch. You should see "Readiness recorded. Freezing the pre-registration and creating the run…",
   then the run page.
4. The smoke is under 5,000,000 estimated tokens, so its start needs no approval.
5. The run page shows determinism `load_invariant` and engine fallbacks 0. **Copy the run page's
   address and keep it.** You send it back at the end.

### 4.5 Watch it

- The run page shows the state (Running), the progress per arm and eval, and **Output health**: per arm
  and eval, completed, failed, tainted and flagged samples, and the unread share.
- A *flag* marks a sample and excludes nothing. An unread share at or above 5% is flagged; look at
  which eval and how many samples (1 of 10 is noise; dozens are not).
- You may close the browser. The run goes on on the server.

### 4.6 Pause and resume (your own)

1. **Pause** when you want the run to take no new work. You should see "Pause accepted… requests under
   way finish first", then Pausing…, then Paused.
2. While paused you can press **Analyse what is stored (partial)**. It is labelled as not a result.
3. **Resume** after your own pause is free. You should see "Resume accepted" and the state Running.

### 4.7 Judge and group phase

Nothing to press. After generation, the judge runs with the key you typed, then the group phase. On the
tenth-size rehearsal: 722 judge rows in 10 evals, all `ok`. A notice "The run is complete" is mailed.

### 4.8 Analyse

1. On the completed run, press **Analyse on the server**. The state goes Analysing → Complete within a
   few minutes.
2. The study page shows the verdict per hypothesis, with p-values, Holm-corrected p-values and the
   equivalence result, the negative-control gate (FAILED in the smoke, by design) and completeness.

### 4.9 The decision report

Open **"Prompt or Physics? The study's own decision"** on the study page. It shows the thesis verdict
by its rules, H1 to H3, the guesser warm-up check and the H0 sampler check. On the tenth-size rehearsal
the verdict was `measures_insensitive`, and H0 read "outside" on both arms because a tenth-size run is
too small for its tolerance. On the full smoke H0 should be inside or very near it.

### 4.10 The bundle

1. Download **Bundle without token records (smaller)**. On the tenth it was 806 KB. On the full smoke
   expect a few MB.
2. **Complete reproducibility bundle** adds the token records. It is large; download it only if asked.

## 5. The pre-registration of the full study

The launch freezes the study and its pre-registration; after that neither can change. For the full
study you publish the frozen pre-registration on OSF **after the freeze and before the start**. The full
study is estimated above 5,000,000 tokens, so its start waits for an admin's approval anyway: launch
(which freezes), publish on OSF, then ask for the start (section 6) and press **Start** once approved.

## 6. What needs an admin's approval

| Action | Rule |
|---|---|
| Start a run estimated above 5,000,000 generated tokens | approval, bound to the frozen study; covers that study's later resumes after your own pause |
| Resume a run that a check or the watchdog stopped | approval, each time |
| Abort a run that has generated anything | approval |
| Withdraw a study | approval |
| Everything else you do: start the smoke, readiness, pre-registration, freeze, judge key, pause, resume after your own pause, analysis, report, bundle | free |

**How to ask.** On the run page, press the button, e.g. **Ask an admin to resume this run**. Write
your reason in "Your reason, for the admin" and press **Send the request**. You see "Waiting for an
admin since …". Every admin sees it and gets a mail; you get the answer by mail and on the page:
"Approved by an admin until …" or "An admin refused the request." An approval does nothing by itself:
**you press the button afterwards** (Start, Resume, Abort). An approval holds for 72 hours.

## 7. Sharing the engine

The engine serves the study and people at the same time: the study's 12 streams plus 4 slots for the
chat and the API. A person's request goes ahead of research in the queue. You may notice the run slowing
down for a while when many people chat. That is expected and changes nothing about the data. A reply
that the engine paused and continued is counted and reported; there is no rule against it.

## 8. When a check stops the run

A stop is a **pause**, never an abort. The page shows a notice "Stopped by a check" above the run
controls: what the check saw, with counts, where and when, and what Resume will recover. You and the
admin get one mail with the same sentences and a link. Nothing is deleted.

**What to do, every time.**

1. Wait until the state is Paused.
2. Write to Jáchym with the run's address and the name of the stop. Most causes are on the server,
   and only the admin can fix them.
3. When he says the cause is fixed, press **Ask an admin to resume this run**. Once approved, press
   **Resume**. Resume generates only the samples that have no completed reply.

**What each stop means.**

| Stop | Meaning | Who acts |
|---|---|---|
| Generations are failing | Eight generations in a row failed on one arm, or half of the last 40 | admin (engine) |
| The entropy server is degraded | Replies were tainted by fallbacks, or the entropy check reported the source degraded | admin (entropy server, device) |
| Token records are missing | The engine's token log is missing for ten samples in a row | admin |
| The scorer is failing / Replies are empty / No answer can be extracted | An eval's scorer, or the model's replies, are broken on one eval | admin, then a fix |
| Samples are missing | Generation ended with samples left | admin |
| The judge refuses requests | Anthropic refused your key (401/403) | **you**: type a new key in the form on the run page, then ask for the resume |
| The judge is not answering / No judge reply can be read / The judge phase failed | Anthropic is down or rate-limiting, or replies cannot be read | wait or admin |
| Generation failed on an error | A sample ended on an error nobody expected | admin |
| The engine does not answer / No reply is making progress | The engine is down or stuck | admin |
| The data disk is nearly full | The server's disk is almost full | admin |

**Other mails.** "The run is complete" at the end. A mail when the run waits for a key after a server
restart: sign in, type your Anthropic key on the run page, press Resume (this resume is free). The
watchdog's mails about the machine go to the admin only.

## 9. Never

- **Never abort where a pause is meant.** An aborted run cannot be resumed and gives no result. For a
  full study, an aborted run still counts as its first run, so a later one is not confirmatory.
- **Never start a second run** while one generates. The server allows one generating run at a time.
- **Never change the study after the freeze.** A changed study is a new study with new hashes.
- **Never share your keys**, neither the api.entropic.science key nor your Anthropic key. Never paste
  them into a mail or a chat.

## 10. What a passing smoke looks like, and what to send back

**It passes when:**

- the run completed with **no stop** and **no taint**;
- **zero fallback tokens** on the run page (readiness and health both say 0);
- every **unread share is below 5%**, except where 1 or 2 of 10–20 samples is above it (note those).
  Watch `source_guessing_self_report` on the control: it was at 6.1% in the tenth;
- every judge row is `ok`;
- the study page shows a verdict (expected `mixed_or_inconclusive` or `invalid`, all hypotheses
  inconclusive, the negative-control gate FAILED by design, completeness near 100%), and the decision
  report renders.

**Send Jáchym:**

1. the run page's address;
2. the bundle without token records;
3. a screenshot or copy of **Output health** and of the study page's verdicts;
4. the decision report's verdict;
5. anything odd: a page that said something unexpected, a button that did nothing, a number that looks
   wrong, a mail you did not expect. Say what you clicked and when.
