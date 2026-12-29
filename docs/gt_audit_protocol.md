# GT reliability audit — protocol (S2.5, A1)

**Question.** DiffusionFER labels are the generation prompts, not human judgements. How reliable is the
label itself? We audit a stratified sample of the 3-class subset with two independent human raters.

## Sample
- 200 stratified images from the 861 usable rows (happy 67, neutral 67, angry 66; seed 42)
- plus the 5 images previously excluded by the face detector (group = excluded_nonface)
- → 205 items in `results/gt_audit_sheet.csv` (analyst copy) and `results/gt_audit_blind.csv` (rater copy, **no label column**)
- gallery: `results/gt_audit_gallery.html` (open locally in a browser; item ids shown under each image)

## Rating procedure (each rater independently, blind to the label)
1. Open the gallery, go through items in order.
2. For each item write **one of** `happy` / `neutral` / `angry` / `unsure` in your column of the blind sheet
   (`rater1_choice` or `rater2_choice`), keyed by `item_id`.
3. Do not discuss with the other rater until both sheets are complete. No time limit per image (~3–5 s each;
   ~10–15 min for 205 items). Optional: add a note (e.g. "blurred", "occluded", "not a face").
4. After both sheets are filled, copy the two columns into `results/gt_audit_sheet.csv` and run
   `python tools/gt_audit_kappa.py` → `results/gt_audit_kappa.json`.

## What is computed
- each rater's match rate against the dataset label (unsure excluded)
- inter-rater raw agreement and **Cohen's κ** (4 categories: 3 emotions + unsure)
- binary "matches the dataset label?" agreement → Cohen's κ
- per-class match rates; lists of disagreements (rater1 vs rater2; rater vs dataset label)
- classification of disagreements: blur / occlusion / non-face / ambiguous expression / likely wrong label (manual, from the notes)

## What goes in the report
one or two sentences: "two blind raters reproduced the dataset label for X % (rater 1) / Y % (rater 2) of the
sample (Cohen's κ = …), i.e. the synthetic-prompt labels are/are not a reliable ground truth; the disagreement
cases are mostly …".


## Update — option D adopted: machine rater (no human raters)
The two-rater sheet is kept for optional later use. The audit reported in the report is the machine-rater
variant: OpenFace MTL (Lab 1 `MTL_backbone.pth`) on the same 205 items → `tools/gt_audit_mtl.py` →
`results/gt_audit_mtl.json` (agreement 0.835 restricted 3-class; no Cohen's κ because a single rater).
