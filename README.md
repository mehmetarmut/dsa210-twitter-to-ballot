# Do Followers Win Seats — or Do Seats Win Followers?
### Twitter attention, party list ranks and the 2023 Turkish parliamentary election

**DSA 210 – Introduction to Data Science · Fall 2026-27 · Sabancı University**
**Author:** Mehmet Armut · **Data:** [#Secim2023](https://doi.org/10.7910/DVN/QJA1ZW) (ViralLab, Sabancı University) + official 2023 candidate lists + elected MPs

> **Status:** ✅ project idea · ✅ data collected · ✅ exploratory analysis ([01](notebooks/01_eda.ipynb), [02](notebooks/02_candidates_and_seats.ipynb)) · ✅ formal hypothesis tests ([03](notebooks/03_hypothesis_tests.ipynb)) · ⏳ machine learning · ⏳ final report

---

## 1. Motivation

Politicians who won a seat on 14 May 2023 had more Twitter followers and grew faster than those who did not. The tempting
reading is *"online attention wins votes."* But Türkiye elects its parliament with **closed party lists**: a candidate wins
**if and only if their rank on the list ≤ the number of seats their list wins in the district**. Inside a list, voters cannot
pick a person — the party already did, when it set the ranks.

That turns one vague question into three testable ones:

1. **Selection** — do parties give electable ranks to politicians who are big or rising on Twitter?
2. **Anticipation** — once lists are public, do candidates in "safe" slots start gaining followers faster?
3. **Seat effect** — comparing candidates *just inside* and *just outside* the seat cutoff, does **winning a seat itself** bring followers?

The cutoff in (3) is decided by how many votes the *whole list* got in the district, which an individual candidate barely
controls — a natural experiment (regression-discontinuity design) that is only possible because of the closed-list rule.

## 2. Data

| Source | Content | Role |
|---|---|---|
| **#Secim2023 profile snapshots** — Harvard Dataverse `profiles/` (12 monthly files) | ~424k daily snapshots (followers, friends, tweets…) of 934–1,714 political accounts, Jul 2022 – Jun 2023 | Twitter attention over time |
| **#Secim2023 account list** — [ViralLab GitHub](https://github.com/ViralLab/Secim2023_Dataset) | party, role and province of each account | party labels |
| **Official final candidate lists** — [Resmî Gazete, 19 Apr 2023, No. 32168 (Mükerrer)](https://www.resmigazete.gov.tr/eskiler/2023/04/20230419M1-1.pdf) | every candidate's **district, party, list rank**, education, occupation | **built for this project:** the 422 pages are scanned images, so they were OCR'd (tesseract, Turkish) and parsed → **12,992 candidates, 87 districts, 24 parties + independents** ([`src/ocr/`](src/ocr)) |
| **28th-term MPs** — [Turkish Wikipedia](https://tr.wikipedia.org/wiki/TBMM_28._d%C3%B6nem_milletvekilleri_listesi) | the 600 MPs elected on 14 May 2023 | outcome |
| **27th-term MPs & 66th cabinet** — Turkish Wikipedia ([MPs](https://tr.wikipedia.org/wiki/TBMM_27._d%C3%B6nem_milletvekilleri_listesi), [cabinet](https://tr.wikipedia.org/wiki/66._T%C3%BCrkiye_H%C3%BCk%C3%BBmeti)) | 598 MPs of 2018–23; cabinet members in office in April 2023 | seniority controls (incumbent MP, minister) |

**Data quality checks.** 578 of 600 elected MPs are found on the OCR'd lists; the rule *rank ≤ list seats* reproduces the
elected/not-elected label for **99.8%** of candidates; 638 #Secim2023 accounts are linked to a 2023 candidacy (565 on
seat-winning lists form the analysis sample).

## 3. Hypotheses

`margin = list rank − seats won by the list in the district` → margin ≤ 0 elected, margin ≥ 1 not elected.

| | H₀ | H₁ | Test |
|---|---|---|---|
| **H1** Party differences | Campaign follower growth has the same distribution across parties | at least one party differs | Kruskal–Wallis + Dunn post-hoc |
| **H2a** Selection | Pre-list Twitter size / growth is unrelated to list rank | larger / faster-growing accounts get better ranks | Spearman within list; logistic regression for an electable slot with party & district controls |
| **H2b** Anticipation | After lists are published, electable and non-electable candidates grow at the same rate | electable candidates accelerate | difference-in-differences (person & week fixed effects) |
| **H2c** Seat effect | No discontinuity in post-election follower growth at the seat cutoff | winners gain more | regression discontinuity (local linear, several bandwidths) + placebo on pre-election growth |

**Machine-learning stage:** predict whether a candidate gets an electable slot from information available *before* the
lists (Twitter size, growth, activity, account age, incumbency, party, district magnitude) with logistic regression and
gradient boosting; compare cross-validated ROC-AUC with and without the Twitter features to measure how much online
attention adds to what the party structure already explains.

## 4. Results

| Hypothesis | Test | Result | Decision (α = .05) |
|---|---|---|---|
| **H1** party differences | Kruskal–Wallis + Dunn (Holm) | H = 136, p < 10⁻²⁴; 19 of 36 party pairs differ | **reject H₀** |
| **H2a** selection — *size* | logit with seniority, list FE, district size; SE by district | 10× more followers → odds of an electable slot ×4.3 (p < .001) | **reject H₀** |
| **H2a** selection — *momentum* | same model | pre-list growth OR = 1.04 (p = .52) | fail to reject |
| **H2b** anticipation | two-way FE difference-in-differences | −0.14 pp/week (p = .09); no break in the event study | fail to reject |
| **H2c** seat effect | RD at the seat cutoff + within-list comparison | +1.6 to +2.5 pp in every design; significant in the rank RD but **covariate balance fails**; within-list +1.8 pp (p = .12) | suggestive, not conclusive |

### Online attention and votes can diverge
![Party trajectories](figures/03_party_trajectories.png)

The median Memleket Partisi account grew ~50% between December and June — far ahead of every other party — yet the
party won no seats. Campaign growth differs strongly across parties ([notebook 01](notebooks/01_eda.ipynb)); the
post-hoc tests put the governing AKP and MHP (with Gelecek) at the bottom, significantly below Memleket, Zafer, İYİ, HDP and CHP
([notebook 03](notebooks/03_hypothesis_tests.ipynb)).

### Parties placed big accounts, not rising ones
![Margin profiles](figures/07_margin_profiles.png)

Candidates in electable slots had about **twice as many followers** before the lists (median 41k vs 21k). This survives
controls for seniority (sitting MP, minister), list and district size: **10× more followers multiplies the odds of an
electable slot by ~4.3**. But **recent growth did not matter** (2.65% vs 2.92%; odds ratio ≈ 1). All 15 cabinet
ministers on the lists were placed first and elected.

### Lists did not move followers; the gap opens only after election day
![Event study](figures/11_h2b_event_study.png)

Once the lists were public, safe-slot candidates did **not** start gaining followers faster (DiD p = .09, slightly
negative). The two groups separate only after the result ([weekly paths](figures/08_weekly_growth_candidates.png)).

### Seats and followers: suggestive, not conclusive
![RD estimates](figures/12_h2c_rd_estimates.png)

At the seat cutoff winners gain about **+1.6 to +2.5 pp more followers after the election**, while placebo windows before
the election show no gap. However, the **balance check fails**: winners just inside the cutoff already had bigger
accounts, because the party sets the ranks. Comparing winners only with losers **from the same list** keeps a similar
estimate (+1.8 pp) but with ~100 candidates in ~30 lists it is not significant (p = .12).

**Answer so far:** parties put established accounts in safe slots, online momentum did not buy a better slot, and winning
a seat *probably* brings followers — attention follows power more than it creates it. A sharper seat-effect test would
use the list vote counts per district (YSK results) as the running variable instead of the party-chosen rank.

## 5. Repository structure

```
├── data/
│   ├── raw/          # #Secim2023 profile snapshots + account list (as downloaded)
│   ├── external/     # candidates_2023.csv (OCR'd official lists), MP lists, cabinet, raw wikitext
│   └── processed/    # daily panel (split by year), accounts, features, candidates_linked (built by src/)
├── figures/          # all charts in this README
├── notebooks/
│   ├── 01_eda.ipynb                     # accounts, parties, events
│   ├── 02_candidates_and_seats.ipynb    # list ranks, selection, anticipation, RD at the seat cutoff
│   ├── 03_hypothesis_tests.ipynb        # formal tests: Dunn, logit, DiD, RD + balance & within-list checks
│   └── make_*_notebook.py               # source of the notebook cells
├── src/
│   ├── download_data.py      # fetch #Secim2023 files from Harvard Dataverse
│   ├── build_dataset.py      # raw JSON -> daily panel, accounts, growth features
│   ├── parse_wikipedia_lists.py  # 27th/28th-term MPs and 2018–23 cabinet from Wikipedia wikitext
│   ├── build_candidates.py   # candidates <-> elected MPs <-> Twitter accounts, margin, seniority
│   └── ocr/                  # Resmî Gazete PDF -> candidates_2023.csv (tesseract + parsing)
└── requirements.txt
```

## 6. Reproduce

```bash
pip install -r requirements.txt
python src/download_data.py          # optional: raw files are already in data/raw
python src/parse_wikipedia_lists.py
python src/build_dataset.py
python src/build_candidates.py
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
# optional, rebuild the candidate table from the PDF (needs tesseract-ocr-tur): bash src/ocr/run_ocr.sh
```

## 7. Limitations

- **Sample:** #Secim2023 tracks accounts chosen before the election (mostly incumbents and party officials), so first-time candidates are under-represented.
- **OCR & name matching:** ~1.5% of candidate rows were lost in OCR; official lists use full legal names, so matching uses ordered-token rules and drops ambiguous cases. A few common names may still be mislinked.
- **Followers ≠ approval:** follower counts measure attention and include bots (documented in the #Secim2023 paper).
- **Alliances:** small parties (DEVA, Gelecek, Saadet, DP; HDP via YSGP) ran on partners' lists; analyses use the *list* a candidate ran on.
- **Snapshot gaps** (e.g. late May 2023) mean daily gains are "change since the last snapshot".

## References

- Najafi, A., Mugurtay, N., Zouzou, Y., Demirci, E., Demirkiran, S., Karadeniz, H. A., & Varol, O. (2024). *First public dataset to study 2023 Turkish general election.* Scientific Reports, 14, 8794. https://doi.org/10.1038/s41598-024-58006-w
- Dataset: https://doi.org/10.7910/DVN/QJA1ZW · Code: https://github.com/ViralLab/Secim2023_Dataset
- Yüksek Seçim Kurulu, Decision 2023/643 — 28th-term final candidate lists, Resmî Gazete 19.04.2023, No. 32168 (Mükerrer).
