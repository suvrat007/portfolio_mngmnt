# Palette validation record

The chart colours in `quantfolio/config.py` are constrained, not chosen. This
file records the validator output they were selected against, so a future
change can be re-checked rather than re-argued.

**Surface tested:** `#111113` — the card background the marks actually render
on. Contrast and lightness-band results are only meaningful against the real
surface, so this is re-run whenever the card colour changes.

**Mode:** dark.

Palettes are validated per *chart*, not as one global set. What matters is
which colours appear together in a single plot: adjacent-pair separation for
lines and grouped bars, all-pairs separation for scatter where any two marks
can land beside each other.

---

## Results

### Two-series charts — portfolio vs benchmark

Used by: cumulative return, rolling volatility, risk contribution vs weight.

```
#3987e5 (blue), #d95926 (orange)          adjacent pairs
  [PASS] Lightness band       all 2 inside L 0.48-0.67
  [PASS] Chroma floor         all 2 >= 0.1
  [PASS] CVD separation       worst #d95926<->#3987e5 dE 26.8 (protan) · tritan 32.4
  [PASS] Normal-vision floor  worst #d95926<->#3987e5 dE 31.8
  [PASS] Contrast vs surface  all 2 >= 3:1
  -> ALL CHECKS PASS
```

### Efficient frontier — sequential field plus identity markers

```
#3987e5 (blue), #d95926 (orange), #199e70 (aqua)     --pairs all
  [PASS] Lightness band       all 3 inside L 0.48-0.67
  [PASS] Chroma floor         all 3 >= 0.1
  [PASS] CVD separation       worst #199e70<->#d95926 dE 9.4 (deutan) · tritan 4.0
  [PASS] Normal-vision floor  worst #199e70<->#3987e5 dE 20.9
  [PASS] Contrast vs surface  all 3 >= 3:1
  -> ALL CHECKS PASS
```

### Single-series charts — drawdown

```
#e66767 (red)
  [PASS] Lightness band, chroma floor, contrast vs surface
  -> ALL CHECKS PASS  (separation checks n/a for one series)
```

### Correlation heatmap — diverging poles

```
#3987e5 (blue) <-> #e66767 (red)          --pairs all
  [PASS] CVD separation       worst dE 19.2 (protan) · tritan 31.4
  [PASS] Normal-vision floor  worst dE 29.0
  [PASS] Contrast vs surface  all 2 >= 3:1
  -> ALL CHECKS PASS
```

Midpoint is neutral grey `#2a2a30`, not a hue — "uncorrelated" has to read as
nothing rather than as a third category. The scale is fixed at −1…+1 rather
than auto-scaled: an auto-scaled correlation matrix makes 0.6 and 0.95 look
equally alarming.

---

## What failed, and what it forced

These are the constraints the results above actually impose.

**Magenta cannot join this set.** Adding `#d55181` fails all-pairs against both
aqua and orange:

```
#d95926, #199e70, #d55181                 --pairs all
  [FAIL] CVD separation       worst #d55181<->#199e70 dE 1.6 (deutan)
  [FAIL] Normal-vision floor  worst #d55181<->#d95926 dE 11.6  (floor is 15)
```

A normal-vision ΔE of 11.6 is below the hard floor — full-colour readers cannot
reliably tell the pair apart, and secondary encoding does not excuse that one.

**Red and magenta cannot be adjacent.** The six-slot superset
`blue, orange, aqua, yellow, magenta, red` fails on its last adjacent pair:

```
  [WARN] CVD separation       worst adjacent #e66767<->#d55181 dE 7.5 (deutan)
  [FAIL] Normal-vision floor  worst adjacent #e66767<->#d55181 dE 7.8
```

**Consequences carried in the code:**

- The efficient frontier highlights exactly three portfolios. The third —
  "your portfolio" — uses primary ink `#fafafa` with a surface ring, not a
  fourth categorical hue. It also outranks the other two in reading order, so
  ink is the correct emphasis regardless.
- Every marker additionally carries a distinct symbol (diamond / star / circle)
  and a direct text label, so identity never rests on colour alone.
- Red is used only where it appears by itself (the drawdown series) or as a
  diverging pole opposite blue — never beside magenta, which is not in the
  palette at all.

---

## Re-running

From the data-viz skill directory:

```bash
node scripts/validate_palette.js "<hex,hex,...>" --mode dark --surface "#111113"
node scripts/validate_palette.js "<hex,hex,...>" --mode dark --surface "#111113" --pairs all
```

Use `--pairs all` for scatter and any chart where two arbitrary marks can sit
side by side; the default adjacent pairlist is right for lines and grouped
bars. If the card surface in `config.Theme` changes, every block above has to
be re-run against the new value.
