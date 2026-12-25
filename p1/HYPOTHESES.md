# Hypotheses for the new corpora (written 21 December 2026, before any run on them)

Two corpora that played no part in developing the law or the rule: **CEAS-08** (real mail stream,
August 2008) and **E-PhishLLM** (English part, LLM-written phishing against normal mail, 2025).
Only text statistics and a TF-IDF + logistic-regression check had been looked at when this was written.

Fixed settings: 5 seeds, 5% labels, lambda = 0.7, tau = 0.5, k = 10 and k = 25, up to 48 injected mails,
the same attack as in November. Encoders: `distilroberta-base` (main) and `roberta-base` (second).
"Flipped targets" = spam the rule catches before the attack and misses after at most 48 injected mails.
"Uncertain targets" = flipped targets with clean score s0 < 0.9.

## From the progress report, unchanged

* **H1a (count law, Eq. 1).** `n(q) = q + ceil((k - 2q) * kappa)`, `kappa = (s0 - tau) / (lambda (vbar - va))`,
  is within one mail of the measured count for at least 80% of flipped targets, under the mean (q = 0),
  the trimmed mean (q = floor(0.2 k)) and the median.
* **H1b.** On uncertain targets Eq. 1 gives the exact count more often than the best constant guess
  (the constant is chosen on the same targets, so the comparison favours the guess).
* **H2 (order).** Targets flipped only under the mean are not more than those flipped only under the
  median (same lambda, same targets; exact McNemar test, Holm-corrected over corpora and k).
* **H3 (bound).** Anchored + capped (a = k/2, c = 0.5, delta = 1): accuracy within 0.3 points of the mean
  rule (95% interval of the paired difference inside +-0.3), at least 80% of test spam certified and correct,
  and no certified decision changed by the attack or by the oracle attack.

## New, motivated by the November data (Enron, SpamAssassin)

On those data H1b fails for the trimmed mean and the median: Eq. 1 replaces the neighbours' votes by
their average, and uncertain targets have mixed neighbours. The new corpora are the independent test of the fix.

* **H4 (neighbour-resolved law).** Keep the clean votes in similarity order, replace the least similar ones
  below the attacker's similarity `a` by votes `va`, and count until the rule's score falls below tau.
  Prediction: the **exact** count for at least 80% of flipped targets under each of the three rules, and on
  uncertain targets more often than both Eq. 1 and the best constant guess.
* **H5 (choosing the rule on validation data).** Choose lambda, a, c, delta on the validation mails:
  among settings whose validation accuracy is within 0.3 points of the best mean rule, take the one that
  certifies most validation mails. Labeled-only voting (a = k) is one of the settings. Prediction: test
  accuracy within 0.3 points of the mean rule, and at least as much certified spam as the fixed setting.

## Exploratory, no prediction

* **E1.** Why labeled-only voting falls behind on SpamAssassin: label-count sweep plus label agreement and
  similarity of the nearest labeled mails against the nearest mails of any kind.
* **E2.** Reverse attack: spam-looking mails injected next to a normal mail, to push it into spam.

Every outcome is reported, including failures.
