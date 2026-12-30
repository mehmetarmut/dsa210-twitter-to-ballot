"""Generates notebooks/04_ml.ipynb. Edit cells here, then:
    python notebooks/make_ml_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/04_ml.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 04 · Machine learning — can Twitter predict who gets a safe slot?

**Task.** Using only information available **before the candidate lists were submitted (9 April 2023)**, predict whether
a candidate ends up in an electable slot (`margin ≤ 0`, i.e. inside the seats their list won).

**The question behind it.** Party structure (which list, how many seats the district has, incumbency, ministers) already
explains a lot. Does adding the candidate's **Twitter profile** improve the prediction? If yes, online attention carries
information about who parties promote that the party structure alone does not.

| Feature set | Features |
|---|---|
| **Structure** | list (party), district magnitude, sitting MP 2018–23, minister in Apr 2023, education (official list) |
| **Twitter** | log followers, follower growth Jan→Mar 2023, tweets per day, log listed count, log friends, account age |
| **Both** | all of the above |

**Evaluation.** Candidates in the same district compete for the same seats, so folds are **grouped by district**
(no district appears in both training and test). 10 × repeated 5-fold stratified group CV, metric ROC-AUC. Models: logistic
regression (L2) and gradient boosting. The gain from Twitter is tested with the **corrected resampled t-test**
(Nadeau & Bengio, 2003), which accounts for overlapping training sets across folds."""))

cells.append(code("""import pandas as pd, numpy as np, matplotlib.pyplot as plt, glob
from pathlib import Path
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.inspection import permutation_importance
import warnings; warnings.filterwarnings('ignore')
ROOT = Path('..'); FIG = ROOT / 'figures'
INK, MUTED, GRID = '#1f2328', '#6e7781', '#e6e8eb'
COL = {'Structure': '#F28C00', 'Twitter': '#7A2E8C', 'Both': '#0077B6'}
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
                     'font.size': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'text.color': INK, 'axes.labelcolor': INK, 'figure.dpi': 110})

cand  = pd.read_csv(ROOT / 'data/processed/candidates_linked.csv', dtype={'twitter_id': str})
acc   = pd.read_csv(ROOT / 'data/processed/accounts.csv', dtype={'id': str})
daily = pd.concat([pd.read_csv(f, parse_dates=['date'], dtype={'id': str})
                   for f in sorted((ROOT / 'data/processed').glob('daily_panel_*.csv.gz'))], ignore_index=True)"""))

cells.append(md("## 1 · Build the pre-list feature table"))
cells.append(code("""t = cand[cand.twitter_id.notna() & (cand.list != 'other')].copy()
def snap(day, window=5):
    day = pd.Timestamp(day)
    return daily[daily.date.between(day - pd.Timedelta(days=window), day)].sort_values('date').groupby('id').last()
jan, mar = snap('2023-01-05'), snap('2023-03-25')          # both strictly before the lists (9 Apr)
t = (t.join(mar[['followers', 'friends', 'tweets', 'listed']], on='twitter_id')
       .join(jan[['followers', 'tweets']].add_suffix('_jan'), on='twitter_id')
       .join(acc.set_index('id')[['account_age_years']], on='twitter_id'))
days = (pd.Timestamp('2023-03-25') - pd.Timestamp('2023-01-05')).days
t['log_followers']  = np.log10(t.followers.clip(lower=1))
t['growth']         = 100 * (t.followers - t.followers_jan) / t.followers_jan
t['tweets_per_day'] = (t.tweets - t.tweets_jan) / days
t['log_listed']     = np.log10(t.listed.clip(lower=0) + 1)
t['log_friends']    = np.log10(t.friends.clip(lower=0) + 1)
t['district_seats'] = t.district.map(cand.groupby('district').elected.sum())
t[['incumbent_mp', 'minister']] = t[['incumbent_mp', 'minister']].astype(int)
t['y'] = (t.margin <= 0).astype(int)

n_all = len(t)
t = t.dropna(subset=['log_followers', 'growth', 'tweets_per_day']).copy()
t['growth'] = t.growth.clip(*t.growth.quantile([.01, .99]))
t['tweets_per_day'] = t.tweets_per_day.clip(0, t.tweets_per_day.quantile(.99))
print(f"{n_all} linked candidates on seat-winning lists; {len(t)} have snapshots before the lists "
      f"(the rest were added to #Secim2023 only in June 2023).")
print(f"positives (electable): {t.y.sum()} ({t.y.mean():.0%}) · districts: {t.district.nunique()}")
display(t.groupby('y')[['log_followers', 'growth', 'tweets_per_day', 'log_listed', 'incumbent_mp', 'minister', 'district_seats']].mean().round(2))"""))

cells.append(md("## 2 · Cross-validated comparison"))
cells.append(code("""CAT = ['list', 'education']
STRUCT = ['district_seats', 'incumbent_mp', 'minister']
TWITTER = ['log_followers', 'growth', 'tweets_per_day', 'log_listed', 'log_friends', 'account_age_years']
SETS = {'Structure': (CAT, STRUCT), 'Twitter': ([], TWITTER), 'Both': (CAT, STRUCT + TWITTER)}

def make_model(cat, num, kind):
    parts = [('num', StandardScaler(), num)] + ([('cat', OneHotEncoder(handle_unknown='ignore'), cat)] if cat else [])
    est = (LogisticRegression(max_iter=5000, C=1.0) if kind == 'Logistic regression'
           else HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, random_state=0))
    return make_pipeline(ColumnTransformer(parts), est)

R, K = 10, 5
X, y, groups = t, t.y.values, t.district.values
scores, oof = {}, {}
for kind in ['Logistic regression', 'Gradient boosting']:
    for name, (cat, num) in SETS.items():
        s, pred = [], np.zeros((R, len(y)))
        for r in range(R):
            for tr, te in StratifiedGroupKFold(K, shuffle=True, random_state=r).split(X, y, groups):
                m = make_model(cat, num, kind).fit(X.iloc[tr][cat + num], y[tr])
                p = m.predict_proba(X.iloc[te][cat + num])[:, 1]
                pred[r, te] = p; s.append(roc_auc_score(y[te], p))
        scores[(kind, name)], oof[(kind, name)] = np.array(s), pred.mean(0)

res = pd.DataFrame([{'model': k, 'features': n, 'ROC-AUC mean': v.mean(), 'sd': v.std()} for (k, n), v in scores.items()])
display(res.round(3))

def corrected_ttest(a, b, n_train, n_test):
    d = a - b; J = len(d)
    var = d.var(ddof=1) * (1 / J + n_test / n_train)
    tstat = d.mean() / np.sqrt(var)
    return d.mean(), tstat, 2 * stats.t.sf(abs(tstat), J - 1)

n_test = len(y) / K; n_train = len(y) - n_test
rows = []
for kind in ['Logistic regression', 'Gradient boosting']:
    for a, b in [('Both', 'Structure'), ('Both', 'Twitter')]:
        dm, ts, p = corrected_ttest(scores[(kind, a)], scores[(kind, b)], n_train, n_test)
        rows.append({'model': kind, 'comparison': f'{a} − {b}', 'ΔAUC': dm, 't': ts, 'p (corrected)': p})
tests = pd.DataFrame(rows); display(tests.round(3))"""))

cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1.15, 1]})
ax = axes[0]
kinds = ['Logistic regression', 'Gradient boosting']
for i, kind in enumerate(kinds):
    for j, name in enumerate(SETS):
        v = scores[(kind, name)]; x = i + (j - 1) * 0.26
        ax.bar(x, v.mean(), width=0.24, color=COL[name], label=name if i == 0 else None)
        ax.errorbar(x, v.mean(), yerr=v.std(), color=INK, elinewidth=1, capsize=0)
        ax.text(x, v.mean() + v.std() + 0.012, f'{v.mean():.2f}', ha='center', fontsize=8)
ax.axhline(0.5, color=MUTED, ls='--', lw=1); ax.text(-0.45, 0.505, 'chance', fontsize=8, color=MUTED, ha='left', va='bottom')
ax.set_xticks(range(len(kinds))); ax.set_xticklabels(kinds); ax.set_ylim(0.4, 1.0); ax.grid(axis='x', visible=False)
ax.set_ylabel('ROC-AUC (10×5 grouped CV, mean ± sd)'); ax.set_title('Adding Twitter to party structure')
ax.legend(frameon=False, ncol=3, loc='upper left', fontsize=8)

ax = axes[1]
for name in SETS:
    fpr, tpr, _ = roc_curve(y, oof[('Logistic regression', name)])
    ax.plot(fpr, tpr, color=COL[name], lw=2, label=f"{name} (AUC {roc_auc_score(y, oof[('Logistic regression', name)]):.2f})")
ax.plot([0, 1], [0, 1], color=MUTED, ls='--', lw=1)
ax.set_xlabel('false positive rate'); ax.set_ylabel('true positive rate')
ax.set_title('ROC, logistic regression (out-of-fold)'); ax.legend(frameon=False, loc='lower right', fontsize=8)
plt.tight_layout(); plt.savefig(FIG / '13_ml_auc.png', dpi=200); plt.show()"""))

cells.append(md("""## 3 · Which features carry the signal?
Permutation importance of the **Both** logistic model, measured out-of-fold: how much the test-fold AUC drops when one
feature is shuffled. Averaged over the grouped folds of 3 repetitions."""))
cells.append(code("""feats = CAT + STRUCT + TWITTER
imp = {f: [] for f in feats}
for r in range(3):
    for tr, te in StratifiedGroupKFold(K, shuffle=True, random_state=r).split(X, y, groups):
        m = make_model(CAT, STRUCT + TWITTER, 'Logistic regression').fit(X.iloc[tr][feats], y[tr])
        pi = permutation_importance(m, X.iloc[te][feats], y[te], scoring='roc_auc', n_repeats=20, random_state=r)
        for f, v in zip(feats, pi.importances_mean):
            imp[f].append(v)
imp = pd.DataFrame({'mean': {f: np.mean(v) for f, v in imp.items()}, 'sd': {f: np.std(v) for f, v in imp.items()}}).sort_values('mean')
label = {'list': 'party list', 'education': 'education', 'district_seats': 'district magnitude', 'incumbent_mp': 'sitting MP 2018–23',
         'minister': 'minister', 'log_followers': 'followers (log)', 'growth': 'follower growth Jan→Mar', 'tweets_per_day': 'tweets per day',
         'log_listed': 'listed count (log)', 'log_friends': 'following count (log)', 'account_age_years': 'account age'}
fig, ax = plt.subplots(figsize=(7.5, 4.2))
colors = [COL['Twitter'] if f in TWITTER else COL['Structure'] for f in imp.index]
ax.barh([label[f] for f in imp.index], imp['mean'], xerr=imp['sd'], color=colors, error_kw={'elinewidth': 1, 'ecolor': INK})
ax.axvline(0, color=INK, lw=0.8); ax.grid(axis='y', visible=False)
ax.set_xlabel('drop in test ROC-AUC when the feature is shuffled')
ax.set_title('Permutation importance (logistic regression, both sets)')
handles = [plt.Rectangle((0, 0), 1, 1, color=COL['Structure']), plt.Rectangle((0, 0), 1, 1, color=COL['Twitter'])]
ax.legend(handles, ['structure', 'Twitter'], frameon=False, loc='lower right')
plt.tight_layout(); plt.savefig(FIG / '14_ml_importance.png', dpi=200); plt.show()
display(imp.round(4))"""))

cells.append(md("""## 4 · Interpretation
| Features | Logistic regression AUC | Gradient boosting AUC |
|---|---|---|
| Structure only | 0.78 | 0.78 |
| Twitter only | 0.73 | 0.67 |
| Both | **0.81** | 0.77 |

- **Party structure alone** already ranks candidates well (AUC ≈ 0.78). By far the most important feature is *which
  list* the candidate is on, followed by being a sitting MP.
- **Twitter alone is informative too** (AUC ≈ 0.73), and its signal comes from account **size** — listed count and
  followers — not from follower growth or tweeting activity. Same "size, not momentum" pattern as H2a.
- **Adding Twitter to structure raises the AUC by ≈ 0.03, but the gain is within fold-to-fold noise** (corrected
  t-test p ≈ 0.24). Twitter does add a lot on top of nothing (Both vs Twitter, p ≈ 0.015), i.e. structure matters more.
- **Gradient boosting does not beat logistic regression** (~330 candidates, ~77 districts): the flexible model overfits,
  so the simpler linear model is the one to trust.

**Answer:** once you know a candidate's party, district and incumbency, their Twitter profile adds little *reliable*
information about whether they get a safe slot. Online popularity mostly mirrors seniority the party already rewards.

**Caveats.** Small sample (only accounts tracked before the election); the target uses seats won *after* the vote, so
part of the variation is electoral luck that no pre-list feature can predict; account size partly proxies seniority not
captured by the incumbency/minister flags (party posts, terms before 2018)."""))

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/04_ml.ipynb'); print('wrote notebooks/04_ml.ipynb')
