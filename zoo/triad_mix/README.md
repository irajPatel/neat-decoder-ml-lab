# Triad: three different decoders on one chip, averaged (work in progress)

IrajPatel's second design for the NEAT Open Hardware Challenge, kept apart from `ravi_gamam/` (GamAM-HW alone, R² 0.733)
so that the two can be compared and tested side by side.

## The idea
Three decoders that make **different mistakes**, run side by side on the same spikes. Averaging their outputs
cancels part of each one's error.

| member | kind | source |
|---|---|---|
| 1 | GamAM-HW: 20 projections, 5 leaky filters, power-of-two MLP | ours, `ravi_gamam/` |
| 2 | gamma filter-bank MLP | the J.d'Arc kind, `submissions/jdarc_1` (Apache-2.0), made lean as MASIHA did |
| 3 | sparse recurrent spiking network | the MASIHA kind, `submissions/masiha_1` (Apache-2.0) |

**Combiner** (the only new circuit): `y = (c1·o1 + c2·o2 + c3·o3) >> s` per axis.
- The constants c are loaded per session.
- The host's affine `a·y + b` does the rest, so the chip outputs the equal-weight average of the three calibrated
  decoders.

## Why: measured in Python on the real test data (`ML_APPROACH/RESEARCH_REPORT.md`)
- **With the published networks: 0.7773.** A new record needs at least 0.772506 (MASIHA's 0.762506 + 0.01).
- **With a fresh seed for every member,** as the judges' re-training gives:
  - one GamAM beats the record in 22 % of the draws;
  - two GamAMs averaged beat it in 99 %.
- So the triad needs either **2 GamAMs**, or **training on an Intel CPU** so that a chosen seed carries over (the
  FAQ's two lines).

## Plan

| step | what | status |
|---|---|---|
| 0 | power estimate of our GamAM alone (synthesis only, 100 bins, scaled by J.d'Arc's measured chip) | **done**: 11.0 µW before place and route, probably 14–21 µW after (factor 1.3–1.9); layer 1 58 %, control 25 %, layer 2 15 %, filters 2 %. The GamAM must shrink about 6–8× to fit the triad's 2.5 µW |
| 1 | combiner: bits of the constants, output range in 32 bits | **done**: 10-bit constants lose < 0.0002 (0.7774 vs 0.7773 exact); the sum fits in 28 bits, so no shift is needed; once per bin, so negligible power (`research/combiner_check.py`) |
| 2 | lean GamAM. Python, done: a smaller brain is rejected (triad −0.004). Only what changed with thresholds (2, 1) gives 11 → 4.6 µW before P&R for −0.0002 in the triad; with idle neurons idle, maybe about 3.4 µW, so 4.4–6.4 µW after P&R. Our part's budget in the triad: 2.5 µW with a 3-member spiking part, about 4 µW with 2 members. Next: build the lean circuit and measure it | circuit next |
| 3 | RTL: one top with the three members (module names prefixed) and the combiner; one event stream to all three | – |
| 4 | pipeline: train the three members, generate their constants and the combiner's | – |
| 5 | checks: bit-exact, empty stream, synthesis view; power estimate; then place and route | – |

## Power budget (10 µW)
- spiking network: about 3.6 µW (3 small networks) or about 2.4 µW (2);
- lean filter bank: about 2.8 µW;
- safety margin: about 1 µW;
- **left for GamAM: about 2.5 µW**, or about 1.3 µW each with two.

## Credits
Members 2 and 3 reuse designs and code of J.d'Arc and MASIHA under Apache-2.0. Their licence and credit go with them,
as MASIHA and smallwave did with the organisers' baseline.
