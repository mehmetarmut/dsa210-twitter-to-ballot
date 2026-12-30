# Do Followers Win Seats — or Do Seats Win Followers?
### Twitter attention, party list ranks and the 2023 Turkish parliamentary election

**DSA 210 – Introduction to Data Science · Fall 2026-27 · Sabancı University**
**Author:** Mehmet Armut · **Data:** [#Secim2023](https://doi.org/10.7910/DVN/QJA1ZW) (ViralLab, Sabancı University) + official 2023 candidate lists (Resmî Gazete) + Wikipedia

### 📊 [Slides (PDF, 10 pages)](presentation/slides.pdf) · 📓 Notebooks: [01 EDA](notebooks/01_eda.ipynb) · [02 Candidates](notebooks/02_candidates_and_seats.ipynb) · [03 Hypothesis tests](notebooks/03_hypothesis_tests.ipynb) · [04 Machine learning](notebooks/04_ml.ipynb)

> **TL;DR** — Elected Turkish MPs had bigger and faster-growing Twitter accounts. But Türkiye uses **closed party lists**,
> so parties, not voters, decide which candidate on a list gets a seat. Linking 424k daily follower snapshots to the
> **official ranks of 12,992 candidates** (OCR'd from the scanned Resmî Gazete), I find:
> 1. **Parties gave safe slots to big accounts, not rising ones.** 10× more followers → ~4× higher odds of an electable rank, even after seniority; follower *growth* did not matter.
> 2. **Publishing the lists did not move followers.** Safe-slot candidates did not speed up before election day.
> 3. **Winning a seat probably brings followers** (+1.6 to +2.5 pp after the election, none before), but the cleanest within-list comparison is not significant.
> 4. **Twitter adds little to party structure in prediction** (ROC-AUC 0.78 → 0.81, not significant).
>
> **Attention follows power more than it creates it.**

---

## 1. Motivation

Politicians who won a seat on 14 May 2023 had more Twitter followers and grew faster during the campaign than those who
did not (median growth 3.0% vs 0.7%). The tempting reading is *"online attention wins votes."*

But Türkiye elects its parliament with **closed-list proportional representation**: a candidate is elected **if and only
if their rank on the party list ≤ the number of seats that list wins in the district**. Inside a list, voters cannot pick a
person — the party already did, when it set the ranks. That turns one vague question into three testable ones:

1. **Selection** — do parties give electable ranks to politicians who are big or rising on Twitter?
2. **Anticipation** — once lists are public, do candidates in safe slots start gaining followers faster?
3. **Seat effect** — comparing candidates *just inside* and *just outside* the seat cutoff, does winning a seat itself bring followers?

## 2. Data and pipeline

| Source | Content | Role |
|---|---|---|
| **#Secim2023 profile snapshots** — [Harvard Dataverse](https://doi.org/10.7910/DVN/QJA1ZW) `profiles/` | 424,502 daily snapshots (followers, friends, tweets, listed) of ~1,750 political accounts, Jul 2022 – Jun 2023 | Twitter attention over time |
| **#Secim2023 account list** — [ViralLab GitHub](https://github.com/ViralLab/Secim2023_Dataset) | party, role and province of each account | party labels |
| **Official final candidate lists** — [Resmî Gazete, 19 Apr 2023, No. 32168 (Mükerrer)](https://www.resmigazete.gov.tr/eskiler/2023/04/20230419M1-1.pdf) | district, party, **list rank**, education, occupation | **built for this project:** 422 scanned pages OCR'd (tesseract, Turkish) → **12,992 candidates in 87 districts** ([`src/ocr/`](src/ocr)) |
| **28th-term MPs** — [Turkish Wikipedia](https://tr.wikipedia.org/wiki/TBMM_28._d%C3%B6nem_milletvekilleri_listesi) | the 600 MPs elected on 14 May 2023 | outcome |
| **27th-term MPs & 66th cabinet** — Turkish Wikipedia ([MPs](https://tr.wikipedia.org/wiki/TBMM_27._d%C3%B6nem_milletvekilleri_listesi), [cabinet](https://tr.wikipedia.org/wiki/66._T%C3%BCrkiye_H%C3%BCk%C3%BBmeti)) | 598 MPs of 2018–23; ministers in office in April 2023 | seniority controls |

```
Resmî Gazete PDF ──OCR──► 12,992 candidates (district, party, rank)
                                   │  name matching (official full names)
Wikipedia MP lists ───────────────►├── elected (578/600 found) ─► margin = rank − seats won by the list
Wikipedia cabinet ────────────────►├── seniority (268 re-running MPs, 15 ministers)
#Secim2023 daily snapshots ───────►└── Twitter features (638 candidates linked)
```

**Quality checks.** The closed-list rule *rank ≤ list seats* reproduces the elected / not-elected label for **99.8%** of
candidates, which validates both the OCR and the matching. Of the 565 linked candidates on seat-winning lists, **330 have
daily snapshots before the election** (the rest were added to #Secim2023 only in June 2023); growth-based analyses use those 330.

## 3. Methods and hypotheses

`margin = list rank − seats won by the list` → **margin ≤ 0: elected**, **margin ≥ 1: not elected**.

| | Question | H₀ | Method |
|---|---|---|---|
| **H1** | Do parties differ in campaign follower growth? | same distribution in every party | Kruskal–Wallis + Dunn post-hoc (Holm) |
| **H2a** | Do big / rising accounts get electable ranks? | Twitter unrelated to an electable slot | logistic regression with seniority, list FE, district magnitude; SE clustered by district |
| **H2b** | Do safe-slot candidates speed up once lists are public? | no change after 9 April | two-way fixed-effects difference-in-differences + event study |
| **H2c** | Does winning a seat bring followers? | no jump at the seat cutoff | regression discontinuity (bandwidths 2–4) with placebo and balance checks; within-list comparison |
| **ML** | Does Twitter improve prediction of an electable slot beyond party structure? | — | logistic regression & gradient boosting, 10×5 CV **grouped by district**, corrected resampled t-test |

## 4. Results

| Hypothesis | Result | Decision (α = .05) |
|---|---|---|
| **H1** party differences | H = 136, p < 10⁻²⁴; 19 of 36 party pairs differ | **reject H₀** |
| **H2a** size | 10× more followers → odds × 4.3 (p < .001), controlling for seniority, list, district | **reject H₀** |
| **H2a** momentum | pre-list growth: odds ratio 1.04 (p = .52) | fail to reject |
| **H2b** anticipation | −0.14 pp/week (p = .09); no break in the event study | fail to reject |
| **H2c** seat effect | +1.6 to +2.5 pp in every design; rank RD significant but **covariate balance fails**; within-list +1.8 pp (p = .12) | suggestive, not conclusive |
| **ML** | ROC-AUC: structure 0.78, Twitter 0.73, both 0.81; gain from Twitter +0.03 (p = .24) | Twitter adds little |

### Online attention and votes can diverge
![Party trajectories](figures/03_party_trajectories.png)

The median Memleket Partisi account grew ~50% between December and June — far ahead of every other party — yet the
party won no seats. The governing AKP and MHP (with Gelecek) grew significantly less than Memleket, Zafer, İYİ, HDP and CHP.

### Parties placed big accounts, not rising ones (H2a)
![Margin profiles](figures/07_margin_profiles.png)

Candidates in electable slots had about **twice as many followers** before the lists (median 41k vs 21k). This survives
controls for seniority (sitting MP, minister), list and district magnitude: **10× more followers ≈ 4.3× higher odds of an
electable slot**. **Follower growth did not matter** (2.65% vs 2.92%). All 15 ministers on the lists were placed first.

### Lists did not move followers (H2b)
![Event study](figures/11_h2b_event_study.png)

Once lists were public, safe-slot candidates did **not** gain followers faster. The groups separate only after election day.

### Seats and followers: suggestive, not conclusive (H2c)
![RD estimates](figures/12_h2c_rd_estimates.png)

At the seat cutoff, winners gain **+1.6 to +2.5 pp more followers after the election**, while placebo windows before the
election show no gap. But the **balance check fails**: winners just inside the cutoff already had bigger accounts, because
the party sets the ranks. Comparing winners only with losers **from the same list** gives a similar estimate (+1.8 pp) that
is not significant with ~100 candidates in ~30 lists (p = .12).

### Machine learning: Twitter adds little to party structure
![ML AUC](figures/13_ml_auc.png)

Predicting an electable slot from pre-list information: party structure alone reaches ROC-AUC 0.78, Twitter alone 0.73,
both 0.81. The +0.03 gain is within fold-to-fold noise (corrected t-test p = .24). The list is by far the most important
feature; on the Twitter side, account **size** (listed count, followers) matters and growth does not
([importance](figures/14_ml_importance.png)). Gradient boosting overfits this small sample and does not beat the linear model.

## 5. Conclusion

Online popularity and electoral success are related, but mostly because **parties reward politicians who are already
prominent**: big accounts get safe slots, rising accounts do not, and safe slots do not boost followers before the vote.
After the vote, winners appear to gain followers that losers do not. Across all four analyses the same pattern holds:
**attention follows power more than it creates it.**

**What is new here.** Linking the #Secim2023 panel to the official candidate ranks (built from scanned PDFs) lets the
closed-list rule separate the party's choice from the voters' choice — something follower counts alone cannot do.

## 6. Limitations and future work

- **Sample:** only 330 candidates have snapshots before the election; #Secim2023 over-represents incumbents and party officials.
- **Seat effect design:** ranks are chosen by parties, so the rank-based RD is not a clean natural experiment. A sharper test
  would use **district-level list vote counts** (YSK) and the D'Hondt vote distance to the marginal seat as the running variable.
- **OCR & name matching:** ~1.5% of candidate rows were lost in OCR; ambiguous name matches are dropped; a few common names may be mislinked.
- **Followers ≠ approval:** follower counts measure attention and include bots (documented in the #Secim2023 paper).
- **Alliances:** small parties (DEVA, Gelecek, Saadet, DP; HDP via YSGP) ran on partners' lists; analyses use the list a candidate ran on.
- **Snapshot gaps** (e.g. late May 2023) mean daily gains are "change since the last snapshot".

## 7. Repository structure

```
├── presentation/slides.pdf          # 10-slide summary (renders on GitHub)
├── data/
│   ├── raw/          # #Secim2023 profile snapshots + account list (as downloaded)
│   ├── external/     # candidates_2023.csv (OCR'd official lists), MP lists, cabinet, raw wikitext
│   └── processed/    # daily panel (split by year), accounts, features, candidates_linked
├── figures/          # all charts
├── notebooks/
│   ├── 01_eda.ipynb                     # accounts, parties, events
│   ├── 02_candidates_and_seats.ipynb    # list ranks, selection, anticipation, RD at the seat cutoff
│   ├── 03_hypothesis_tests.ipynb        # formal tests: Dunn, logit, DiD, RD + balance & within-list checks
│   ├── 04_ml.ipynb                      # grouped-CV prediction of an electable slot
│   └── make_*_notebook.py               # source of the notebook cells
├── src/
│   ├── download_data.py          # fetch #Secim2023 files from Harvard Dataverse
│   ├── parse_wikipedia_lists.py  # 27th/28th-term MPs and 2018–23 cabinet from Wikipedia wikitext
│   ├── build_dataset.py          # raw JSON -> daily panel, accounts, growth features
│   ├── build_candidates.py       # candidates <-> elected MPs <-> Twitter accounts, margin, seniority
│   └── ocr/                      # Resmî Gazete PDF -> candidates_2023.csv (tesseract + parsing)
└── requirements.txt
```

## 8. Reproduce

```bash
pip install -r requirements.txt
python src/download_data.py           # optional: raw files are already in data/raw
python src/parse_wikipedia_lists.py
python src/build_dataset.py
python src/build_candidates.py
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
# optional, rebuild the candidate table from the PDF (needs tesseract-ocr-tur): bash src/ocr/run_ocr.sh
```

## References

- Najafi, A., Mugurtay, N., Zouzou, Y., Demirci, E., Demirkiran, S., Karadeniz, H. A., & Varol, O. (2024). *First public dataset to study 2023 Turkish general election.* Scientific Reports, 14, 8794. https://doi.org/10.1038/s41598-024-58006-w
- Dataset: https://doi.org/10.7910/DVN/QJA1ZW · Code: https://github.com/ViralLab/Secim2023_Dataset
- Yüksek Seçim Kurulu, Decision 2023/643 — 28th-term final candidate lists, Resmî Gazete 19.04.2023, No. 32168 (Mükerrer).
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
