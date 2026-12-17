"""Generates notebooks/03_hypothesis_tests.ipynb. Edit cells here, then:
    python notebooks/make_tests_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/03_hypothesis_tests.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 03 · Formal hypothesis tests

Notebooks 01–02 explored the data. Here each hypothesis gets one pre-specified test, with the controls the exploratory
results showed we need. Significance level **α = 0.05**; standard errors are clustered where observations share a
district or a person.

| | Test | Unit |
|---|---|---|
| **H1** party differences | Kruskal–Wallis + Dunn post-hoc (Holm-corrected) | account |
| **H2a** selection | logistic regression, electable slot ~ Twitter + seniority + list + district size, SE clustered by district | candidate |
| **H2b** anticipation | difference-in-differences, person & week fixed effects, SE clustered by person | candidate × week |
| **H2c** seat effect | local-linear regression discontinuity at the seat cutoff, SE clustered by district, placebo + balance checks | candidate |

**New in this notebook — seniority controls** (`src/parse_wikipedia_lists.py`): whether the candidate was a sitting MP of
the 27th term (2018–23) and whether they were a cabinet member in April 2023 (66th government)."""))

cells.append(code("""import pandas as pd, numpy as np, matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import scikit_posthocs as sp
from scipy import stats
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
ROOT = Path('..'); FIG = ROOT / 'figures'
INK, MUTED, GRID = '#1f2328', '#6e7781', '#e6e8eb'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
                     'font.size': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'text.color': INK, 'axes.labelcolor': INK, 'figure.dpi': 110})

feat  = pd.read_csv(ROOT / 'data/processed/account_features.csv', dtype={'id': str})
cand  = pd.read_csv(ROOT / 'data/processed/candidates_linked.csv', dtype={'twitter_id': str})
daily = pd.concat([pd.read_csv(f, parse_dates=['date'], dtype={'id': str})
                   for f in sorted((ROOT / 'data/processed').glob('daily_panel_*.csv.gz'))], ignore_index=True)
print(f"{len(feat):,} accounts · {len(cand):,} candidates · {cand.incumbent_mp.sum()} incumbent MPs re-running · "
      f"{cand.minister.sum()} ministers on the lists")"""))

# ---------------- H1
cells.append(md("""## H1 · Do parties differ in campaign follower growth?
H₀: campaign growth (10 Mar → 14 May 2023) has the same distribution in every party. Growth is heavy-tailed, so a
rank-based test is used; effect size ε² = H / (n − 1)."""))
cells.append(code("""PARTIES = ['AKP', 'CHP', 'HDP', 'MHP', 'IYI', 'DEVA', 'GELECEK', 'ZAFER', 'MEMLEKET']
h1 = feat[feat.party.isin(PARTIES) & feat.campaign_follower_growth_pct.notna()]
H, p = stats.kruskal(*[g.campaign_follower_growth_pct for _, g in h1.groupby('party')])
print(f"Kruskal–Wallis: H = {H:.1f}, df = {h1.party.nunique() - 1}, p = {p:.1e}, ε² = {H / (len(h1) - 1):.2f}, n = {len(h1)}")

dunn = sp.posthoc_dunn(h1, val_col='campaign_follower_growth_pct', group_col='party', p_adjust='holm')
order = h1.groupby('party').campaign_follower_growth_pct.median().sort_values(ascending=False).index
dunn = dunn.loc[order, order]
display(h1.groupby('party').campaign_follower_growth_pct.agg(n='size', median='median').loc[order].round(2).T)

fig, ax = plt.subplots(figsize=(6.5, 5.2))
sig = (dunn < 0.05).astype(float).where(~np.eye(len(order), dtype=bool))
ax.imshow(sig, cmap='Blues', vmin=0, vmax=1.6)
for i in range(len(order)):
    for j in range(len(order)):
        if i != j:
            v = dunn.iloc[i, j]
            ax.text(j, i, '<.001' if v < 0.001 else ('<.01' if v < 0.01 else f'{v:.2f}'), ha='center', va='center', fontsize=7.5,
                    color='white' if v < 0.05 else INK)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=45, ha='right')
ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.grid(False)
ax.set_title('Dunn post-hoc p-values (Holm); blue = different at α = .05')
plt.tight_layout(); plt.savefig(FIG / '10_h1_dunn.png', dpi=200); plt.show()
print('significant pairs:', int((dunn.values[np.triu_indices(len(order), 1)] < 0.05).sum()), 'of', len(order) * (len(order) - 1) // 2)"""))
cells.append(md("**Decision H1:** reject H₀ — parties differ. The post-hoc table shows *which*: the governing AKP and MHP (together with Gelecek) grew significantly less than Memleket, Zafer, İYİ, HDP and CHP; Memleket differs from most parties but **not** from Zafer or İYİ."))

# ---------------- H2a
cells.append(md("""## H2a · Selection: does Twitter predict getting an electable slot?
Sample: candidates on the seven lists that won seats and who have a #Secim2023 account. Outcome: `electable` =
margin ≤ 0. Twitter is measured **before the lists** (followers on 1 Dec 2022, growth 1 Dec 2022 → 5 Feb 2023).
Model 1 = Twitter only; Model 2 adds seniority, list fixed effects and district magnitude (seats in the district).
H₀: the Twitter coefficients are zero in Model 2."""))
cells.append(code("""t = cand[cand.twitter_id.notna() & (cand.list != 'other')].set_index('twitter_id').copy()
d = daily[daily.id.isin(t.index)]
def followers_at(day, window=5):
    day = pd.Timestamp(day)
    return d[d.date.between(day - pd.Timedelta(days=window), day)].sort_values('date').groupby('id').followers.last()
for k, v in {'dec01': '2022-12-01', 'feb05': '2023-02-05', 'may13': '2023-05-13', 'jun30': '2023-06-30',
             'mar25': '2023-03-25', 'apr08': '2023-04-08'}.items():
    t[k] = followers_at(v)
t['log_followers'] = np.log10(t.dec01)
t['growth_pre'] = 100 * (t.feb05 - t.dec01) / t.dec01
t['growth_campaign'] = 100 * (t.may13 - t.apr08) / t.apr08
t['growth_postelect'] = 100 * (t.jun30 - t.may13) / t.may13
t['electable'] = (t.margin <= 0).astype(int)
t['district_seats'] = t.district.map(cand.groupby('district').elected.sum())
t[['incumbent_mp', 'minister']] = t[['incumbent_mp', 'minister']].astype(int)
h2a = t.dropna(subset=['log_followers', 'growth_pre']).copy()
h2a['growth_pre_w'] = h2a.growth_pre.clip(*h2a.growth_pre.quantile([.01, .99]))
print(len(h2a), 'candidates ·', h2a.electable.mean().round(2), 'share electable')
display(h2a.groupby('electable')[['log_followers', 'growth_pre', 'incumbent_mp', 'minister']].mean().round(2))

fits = {}
for name, f in {'M1 Twitter only': 'electable ~ log_followers + growth_pre_w',
                'M2 + seniority + list + district': 'electable ~ log_followers + growth_pre_w + incumbent_mp + C(list) + district_seats'}.items():
    fits[name] = smf.logit(f, data=h2a).fit(disp=0, cov_type='cluster', cov_kwds={'groups': h2a.district.astype('category').cat.codes})
rows = []
for name, m in fits.items():
    for v in ['log_followers', 'growth_pre_w', 'incumbent_mp']:
        if v in m.params:
            ci = np.exp(m.conf_int().loc[v])
            rows.append({'model': name, 'variable': v, 'odds_ratio': np.exp(m.params[v]), 'ci_low': ci[0], 'ci_high': ci[1], 'p': m.pvalues[v]})
    rows.append({'model': name, 'variable': 'pseudo R²', 'odds_ratio': m.prsquared})
display(pd.DataFrame(rows).round(3))"""))
cells.append(md("""Reading the odds ratios: `log_followers` is per **10× more followers**; `growth_pre_w` per **1 percentage point** of
pre-list growth. **Ministers are not in the model:** all 15 ministers on the lists were placed at rank 1 and all were
elected, so the variable predicts the outcome perfectly and cannot be estimated by logistic regression.

**Decision H2a:** account *size* predicts an electable slot even after seniority, list and district are controlled
(reject H₀ for size); pre-list *momentum* does not (fail to reject)."""))

# ---------------- H2b
cells.append(md("""## H2b · Anticipation: do safe-slot candidates speed up once lists are public?
Weekly panel, 1 Feb → 13 May 2023. `post` = weeks after the lists were submitted (9 April). Two-way fixed effects
(person, week) absorb level differences between people and common shocks; the coefficient on `electable × post` is the
difference-in-differences. H₀: it equals 0. An event-study version checks for pre-trends."""))
cells.append(code("""w = d[(d.date >= '2023-01-25') & (d.date <= '2023-05-13')].sort_values('date')
w = (w.groupby(['id', pd.Grouper(key='date', freq='W')]).followers.last()
       .groupby(level=0).pct_change().mul(100).rename('wg').reset_index().dropna())
w = w.merge(t[['electable', 'district']], left_on='id', right_index=True)
w['wg'] = w.wg.clip(*w.wg.quantile([.01, .99]))
w['post'] = (w.date >= '2023-04-09').astype(int)
did = smf.ols('wg ~ electable:post + C(id) + C(date)', data=w).fit(cov_type='cluster', cov_kwds={'groups': w.id.astype('category').cat.codes})
b, se = did.params['electable:post'], did.bse['electable:post']
print(f"DiD estimate: {b:+.3f} pp/week (SE {se:.3f}, 95% CI {b - 1.96 * se:+.3f} to {b + 1.96 * se:+.3f}, p = {did.pvalues['electable:post']:.2f}) "
      f"· {w.id.nunique()} candidates × {w.date.nunique()} weeks")

# event study: electable × week dummies, omitting the last week before the lists (reference)
ref = w[w.date < '2023-04-09'].date.max()
weeks = sorted(w.date.unique())
names = []
for k, wkd in enumerate(weeks):
    if wkd == ref: continue
    col = f'ev{k}'; w[col] = ((w.date == wkd) & (w.electable == 1)).astype(int); names.append((col, pd.Timestamp(wkd)))
es = smf.ols('wg ~ ' + ' + '.join(c for c, _ in names) + ' + C(id) + C(date)', data=w).fit(
        cov_type='cluster', cov_kwds={'groups': w.id.astype('category').cat.codes})
cols = [c for c, _ in names]; lab = pd.DatetimeIndex([d_ for _, d_ in names])
co = es.params[cols].values; ci = es.conf_int().loc[cols].values
# show coefficients relative to the average pre-list week (the single reference week is arbitrary)
pre_mean = np.mean(np.r_[co[lab < pd.Timestamp('2023-04-09')], 0.0])
co_c, lo_c, hi_c = co - pre_mean, ci[:, 0] - pre_mean, ci[:, 1] - pre_mean
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.errorbar(lab, co_c, yerr=[co_c - lo_c, hi_c - co_c], fmt='o', color='#0077B6', ecolor='#0077B6', elinewidth=1, capsize=0)
ax.scatter([ref], [0 - pre_mean], color='#0077B6', zorder=3)
ax.axhline(0, color=MUTED, lw=0.8); ax.axvline(pd.Timestamp('2023-04-09'), color=INK, ls='--', lw=1)
ax.text(pd.Timestamp('2023-04-09'), 1.0, ' lists submitted', transform=ax.get_xaxis_transform(), fontsize=8, color=MUTED, va='bottom')
ax.set_ylabel('electable − not electable\\n(pp weekly growth, vs pre-list avg)'); ax.set_title('Event study: no break when lists become public', pad=16)
plt.tight_layout(); plt.savefig(FIG / '11_h2b_event_study.png', dpi=200); plt.show()"""))

# ---------------- H2c
cells.append(md("""**Decision H2b:** fail to reject H₀ — no evidence that safe-slot candidates gained followers faster once lists were
public; if anything the point estimate is slightly negative and the event-study shows no break at the list date."""))

cells.append(md("""## H2c · Seat effect: regression discontinuity at the seat cutoff
Running variable `x = margin − 0.5` (x < 0 elected). Local-linear fit with separate slopes on each side, uniform kernel,
bandwidths 2–4 ranks; outcome winsorised at 1/99%; SE clustered by district. H₀: no jump in post-election growth.
**Validity checks:** (i) placebo outcomes measured before the election should show no jump; (ii) pre-determined covariates
(followers, incumbency) should be balanced at the cutoff — otherwise the comparison is not like-for-like."""))
cells.append(code("""def rd(df, y, bw):
    s = df[df.margin.between(-bw + 1, bw)].dropna(subset=[y]).copy()
    s['x'] = s.margin - 0.5; s['win'] = (s.x < 0).astype(int)
    s['yy'] = s[y].clip(*s[y].quantile([.01, .99])) if s[y].nunique() > 2 else s[y]
    m = smf.ols('yy ~ win * x', data=s).fit(cov_type='cluster', cov_kwds={'groups': s.district.astype('category').cat.codes})
    return dict(outcome=y, bw=bw, n_win=int(s.win.sum()), n_lose=int((1 - s.win).sum()), jump=m.params['win'],
                ci_low=m.conf_int().loc['win', 0], ci_high=m.conf_int().loc['win', 1], p=m.pvalues['win'])

res = pd.DataFrame([rd(t, y, bw) for y in ['growth_postelect', 'growth_campaign', 'growth_pre', 'log_followers', 'incumbent_mp']
                    for bw in (2, 3, 4)])
res['role'] = res.outcome.map({'growth_postelect': 'main', 'growth_campaign': 'placebo', 'growth_pre': 'placebo',
                               'log_followers': 'balance', 'incumbent_mp': 'balance'})
display(res.round(3))

main = res[res.outcome == 'growth_postelect']
fig, ax = plt.subplots(figsize=(7, 3.4))
lab = {'growth_postelect': 'Post-election growth (main)', 'growth_campaign': 'Campaign growth (placebo)', 'growth_pre': 'Pre-list growth (placebo)'}
for k, (y, name) in enumerate(lab.items()):
    for j, bw in enumerate((2, 3, 4)):
        r = res[(res.outcome == y) & (res.bw == bw)].iloc[0]
        yy = k + (j - 1) * 0.22
        col = '#0077B6' if y == 'growth_postelect' else MUTED
        ax.plot([r.ci_low, r.ci_high], [yy, yy], color=col, lw=2)
        ax.scatter(r.jump, yy, color=col, s=28, zorder=3)
        ax.text(r.ci_high + 0.15, yy, f'bw {bw}', fontsize=7, va='center', color=MUTED)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(3)); ax.set_yticklabels(list(lab.values())); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
ax.set_xlabel('jump at the seat cutoff, winners − losers (pp), 95% CI clustered by district')
ax.set_title('Rank-based RD: post-election growth jumps, placebos do not')
plt.tight_layout(); plt.savefig(FIG / '12_h2c_rd_estimates.png', dpi=200); plt.show()"""))

cells.append(md("""**The balance check fails.** At the cutoff, winners have clearly larger accounts (log followers jump of +0.3 to
+0.8, i.e. 2–6× more followers) and differ in incumbency. Ranks are set by the party, so "just inside" vs "just outside"
the cutoff mixes the seat with who the party chose to put higher — the rank-based RD is **not** a clean natural
experiment. Two more defensible comparisons:

1. **Covariate-adjusted RD:** the same model controlling for log followers and incumbency.
2. **Within-list comparison:** list fixed effects, so winners are compared only with losers **from the same party list in
   the same district** (plus followers and incumbency controls). This is the cleanest design available with rank data,
   but only lists with linked candidates on both sides of the cutoff contribute."""))
cells.append(code("""def adjusted(df, y, bw=3):
    s = df[df.margin.between(-bw + 1, bw)].dropna(subset=[y, 'log_followers']).copy()
    s['x'] = s.margin - 0.5; s['win'] = (s.x < 0).astype(int); s['yy'] = s[y].clip(*s[y].quantile([.01, .99]))
    m = smf.ols('yy ~ win * x + log_followers + incumbent_mp', data=s).fit(cov_type='cluster', cov_kwds={'groups': s.district.astype('category').cat.codes})
    return m.params['win'], *m.conf_int().loc['win'], m.pvalues['win'], int(m.nobs), s.district.nunique()

def within_list(df, y):
    s = df.dropna(subset=[y, 'log_followers']).copy()
    s['won'] = (s.margin <= 0).astype(int); s['lst'] = s.district + '|' + s.party
    s = s.groupby('lst').filter(lambda g: g.won.nunique() == 2)
    s['yy'] = s[y].clip(*s[y].quantile([.01, .99]))
    m = smf.ols('yy ~ won + log_followers + incumbent_mp + C(lst)', data=s).fit(cov_type='cluster', cov_kwds={'groups': s.lst.astype('category').cat.codes})
    return m.params['won'], *m.conf_int().loc['won'], m.pvalues['won'], int(m.nobs), s.lst.nunique()

rows = []
for y in ['growth_postelect', 'growth_campaign', 'growth_pre']:
    for name, fn in [('RD bw 3, adjusted', adjusted), ('within-list FE', within_list)]:
        e, lo, hi, pv, n, g = fn(t, y)
        rows.append({'design': name, 'outcome': y, 'estimate_pp': e, 'ci_low': lo, 'ci_high': hi, 'p': pv, 'n': n, 'clusters': g})
robust = pd.DataFrame(rows); display(robust.round(3))"""))
cells.append(md("""**Decision H2c:** the post-election advantage of winners is **positive in every design** (+1.6 to +2.5 pp) and placebo
outcomes show no such gap — but once winners are compared only with losers from the same list, the estimate
(≈ +1.8 pp, p ≈ 0.12) is no longer statistically significant (≈ 30 lists, ~100 candidates). Verdict: **suggestive evidence that
seats bring followers, not conclusive.** A sharper test needs the list vote counts per district (YSK results), so that
the running variable is the *vote* distance to winning the marginal seat rather than the party-chosen rank."""))

cells.append(md("## Summary of decisions"))
cells.append(code("""m2 = fits['M2 + seniority + list + district']
summary = pd.DataFrame([
    ['H1', 'Kruskal–Wallis', f'H = {H:.0f}, p = {p:.0e}', 'reject H₀'],
    ['H2a (size)', 'logit M2, log followers', f"OR = {np.exp(m2.params['log_followers']):.2f}, p = {m2.pvalues['log_followers']:.3f}",
        'reject H₀' if m2.pvalues['log_followers'] < .05 else 'fail to reject'],
    ['H2a (momentum)', 'logit M2, pre-list growth', f"OR = {np.exp(m2.params['growth_pre_w']):.2f}, p = {m2.pvalues['growth_pre_w']:.3f}",
        'reject H₀' if m2.pvalues['growth_pre_w'] < .05 else 'fail to reject'],
    ['H2b', 'two-way FE DiD', f"β = {b:+.3f} pp/wk, p = {did.pvalues['electable:post']:.2f}",
        'reject H₀' if did.pvalues['electable:post'] < .05 else 'fail to reject'],
    ['H2c (rank RD)', 'RD, bandwidth 3', f"jump = {main[main.bw == 3].jump.iloc[0]:+.2f} pp, p = {main[main.bw == 3].p.iloc[0]:.3f}",
        'reject H₀, but balance fails'],
    ['H2c (within list)', 'list FE + controls', (lambda r: f"β = {r.estimate_pp:+.2f} pp, p = {r.p:.2f}")(robust[(robust.design == 'within-list FE') & (robust.outcome == 'growth_postelect')].iloc[0]),
        'fail to reject (suggestive)'],
], columns=['hypothesis', 'test', 'estimate', 'decision (α = .05)'])
display(summary)"""))

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/03_hypothesis_tests.ipynb'); print('wrote notebooks/03_hypothesis_tests.ipynb')
