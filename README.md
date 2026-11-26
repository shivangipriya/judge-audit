# AI Judge Audit

A partial reanalysis of the public MT-Bench human-judgment data released with "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (Zheng et al., 2023, https://arxiv.org/abs/2306.05685).

It counts how often GPT-4's pairwise verdicts match human expert votes, and how often human experts match each other. It is not a new experiment and not an exact replication of the paper.

## Results (this run)

Pooled over both turns. Intervals are 95% question-level bootstrap intervals (resampling the 80 questions, 2,000 resamples, fixed seed).

| Setup | GPT-4 vs human | Human vs human |
|---|---|---|
| Ties removed (S2) | 84.6% (81.8 to 87.3), 1,723 vote pairs | 81.4% (77.7 to 85.2), 953 vote pairs |
| Ties included (S1) | 65.9% (62.7 to 68.8), 2,668 vote pairs | 64.8% (61.3 to 68.4), 1,428 vote pairs |

By turn (estimates): S2 GPT-4 vs human 84.6% (turn 1) and 84.6% (turn 2); S2 human vs human 81.0% and 81.9%.

GPT-4 changed its verdict when the answer order was swapped in 380 of 2,400 pairwise verdicts (15.8%). That label comes from the dataset.

These are descriptive estimates. The intervals overlap and no test of the difference between the two judges was run, so this does not show that GPT-4 agrees with humans more or less than humans agree with each other.

The paper's text reports 85% (GPT-4 vs human) and 81% (human vs human) for the ties-removed case. This run is close to both. Some vote-pair counts equal numbers in the paper's Table 5 (1,343 for turn 1 with ties; 859 for turn 1 without ties).

## Interactive demo

Open `index.html` in a browser (no server, no network). Choose ties in or out, the turn, a question category and a model pair; both agreement numbers and their intervals update. Click a row in the category or model-pair table to filter on it. A browser below lists the 248 comparisons where GPT-4 gave a non-tie verdict and a strict majority of expert votes went the other way, with both answers shown. A "judge it yourself" card hides the verdicts, lets you pick A, B or tie, then reveals GPT-4's verdict and the expert votes. Your pick is not saved and is not research data; the cases were chosen because GPT-4 and the human majority disagreed, so they are not typical. The in-page intervals use 2,000 resamples like the Python script but a different random generator, so bounds can differ by about 0.1 point. Build it with `python make_demo.py`.

## Comparison with the paper

| Quantity | Paper | This run |
|---|---|---|
| GPT-4 vs human, ties removed | 85% (text, section 4.2) | 84.6% |
| Human vs human, ties removed | 81% (text, section 4.2) | 81.4% |
| Vote counts, Table 5(a) first turn | 1,343 (with ties), 859 (without) | same |

Differences in how this was done: the paper reports point values only; this adds question-level intervals. The paper's appendix D.3 notes that human-vs-human agreement is a lower estimate because a split vote scores one agreeing pair out of three. The paper also uses a "human majority" judge, which is not computed here.

## Extension

The paper breaks agreement down by model pair (its Figure 2, non-tie votes). This project adds a slice by question category (8 categories x 10 questions; the mapping comes from the question blocks 81-160 and was checked against the question text) and shows the number of vote pairs behind every slice. Slices can be small, so the interactive page marks them. These per-category numbers are exploratory and not in the paper.

## Method

- Data: `lmsys/mt_bench_human_judgments` (CC-BY-4.0), revision pinned in `fetch_data.py`. 3,355 human votes and 2,400 GPT-4 pairwise verdicts.
- The counting follows the dataset authors' public Colab notebook (linked from the dataset card): pooled counts over vote pairs, by turn, using judges named "expert" only. That leaves 2,668 of the 3,355 human votes. The other 687 votes are from judges labelled "author" in the data and are excluded, as in the notebook.
- A comparison is (question, model pair, turn). Pairs stored in swapped order are merged.
- GPT-4 vs human: each human vote against the single GPT-4 verdict. Human vs human: every pair of votes from two different judges on the same comparison. No expert judge votes twice on a comparison in this data (checked by a test).
- S1 counts GPT-4 "inconsistent" verdicts as ties. S2 drops any vote pair that contains a tie.
- Intervals resample whole questions, because comparisons on the same question are not independent.

## Attribution

The agreement counting follows the logic of the dataset authors' public notebook and of `fastchat/llm_judge/compute_agreement.py` in https://github.com/lm-sys/FastChat (Apache-2.0). This code is a separate implementation written for this project, with its own structure, and does not copy their source. The question-level bootstrap, the repeated-judge check and the report are new here. Data: CC-BY-4.0, lmsys, linked above.

## Limits

- Only the released vote files are used. No new GPT-4 calls were made. Single-answer grading and the Chatbot Arena data are not covered.
- Agreement with these annotators on these 80 questions does not show that GPT-4 is a correct judge.
- Order bias beyond the dataset's "inconsistent" label is not measured.

## Testing

60 tests, `python -m unittest discover -s tests -v`:
- Counting logic on small constructed cases, tie and order handling, expert filter, repeated-judge handling.
- Bad input: unknown winner values raise, a duplicate GPT-4 verdict raises, empty input and all-tie input are handled, a missing data file gives a clear message.
- Properties that must not change results: reordering rows, flipping the stored model order, renaming judges and question ids.
- The bootstrap interval covers the true value at about the nominal rate on simulated data.
- `results.json` matches a fresh run on the real data; the data files match their pinned checksums.
- The report and demo contain no external requests, no overclaiming wording, and numbers equal to `results.json`. The demo's in-browser counts match the Python counts in all 12 setup/turn/judge-pair cells, and category and model-pair slices add up to the whole.
- Outside the repo, the authors' notebook functions were run on the same data. All 8 turn x setup x judge-pair cells matched in both agree and total counts (for example 886 of 1,343 and 727 of 859). That notebook has no licence, so it is not included here.

## Run

```
pip install -r requirements.txt
python fetch_data.py
python judge_audit.py      # writes results.json
python make_report.py      # writes report.html
python make_demo.py        # writes demo.html (the same page as the shipped index.html)
python -m unittest discover -s tests -v
```

## Future improvements

- Add the paper's human-majority judge and its Table 13 author-vote results.
- Add the single-answer-grading and Chatbot Arena data.
- Test whether the per-category differences hold up (the current slices are descriptive only).

Maintained by [Shivangi Priya](https://www.linkedin.com/in/shivangii-priyaa)
