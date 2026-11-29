---
title: Explaining Model Predictions: Permutation Importance, Partial Dependence and Shapley Values from Scratch
minutes: 75
group: 
lessons: a0204, a0211, a0218
---
:::goals What you will be able to do
- Say why a tree model's built-in feature importance misleads, and measure importance honestly with permutation on held-out data
- Draw partial dependence and individual (ICE) curves from scratch and read what they can and cannot show
- Compute exact Shapley values for one prediction, check that they add up, and turn them into the reason codes a lender must give
:::

:::prereq Before you start
- **Needs**: {{NEEDS}}
- **Type**: Lesson (concepts with code). **Time**: about 75 minutes.
:::

:::plain The idea in one line
A model's explanation answers a precise question, such as "how much worse does it get without this feature?" or "how much did this feature move this one prediction?"; pick the question first, then the method, and never read an explanation as a cause.
:::

## The problem

A lender's random forest declines a loan. The applicant asks why, and in many countries they are owed an answer: US lenders must give the principal reasons for an adverse decision, and the EU's GDPR gives people subject to solely automated decisions a right to meaningful information about the logic involved. The data team opens the model's feature importance chart, and the third most important feature is `branch_id`, a number that identifies the branch and should mean nothing. Either the bank has a branch problem, or the chart is wrong.

## Two kinds of question

| Question | Scope | Method in this lesson |
|---|---|---|
| Which features does the model rely on overall? | Global | Permutation importance |
| How does the prediction change as one feature changes? | Global, by feature | Partial dependence, ICE curves |
| Why did this applicant get this score? | Local, one prediction | Shapley values |

## The data and the model

The data below is synthetic, so we know the truth: default risk depends on the debt ratio, late payments and income; `age` and `branch_id` have no effect at all.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(7)
n = 4000
income = rng.lognormal(10.6, 0.4, n)                      # yearly income
debt_ratio = rng.beta(2, 5, n)                            # debt payments / income
late = rng.poisson(0.6, n)                                # late payments in two years
age = rng.integers(21, 70, n)                             # no effect on risk
branch = rng.integers(0, 500, n)                          # an id with no effect on risk
logit = -1.2 + 3.5 * debt_ratio + 0.9 * late - 0.8 * (np.log(income) - 10.6) / 0.4
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X = pd.DataFrame({"income": income, "debt_ratio": debt_ratio, "late_payments": late, "age": age, "branch_id": branch})

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=0).fit(Xtr, ytr)
print("test AUC", round(roc_auc_score(yte, model.predict_proba(Xte)[:, 1]), 3))
print(pd.Series(model.feature_importances_, X.columns).sort_values(ascending=False).round(3).to_string())
```

The built-in importance ranks `branch_id` and `age` above `late_payments`. That number is the mean decrease in impurity: how much each feature's splits purified the training data. A feature with many distinct values offers many split points, and a deep forest uses them to fit noise in the training set, so impurity importance favours high-cardinality features and measures training fit, not what the model needs on new data.

## Permutation importance

Shuffle one column of the test set, which breaks its link to the target while keeping its distribution, and measure how much the score drops. A feature the model truly relies on costs a lot when shuffled; a noise feature costs nothing.

```python
def permutation_importance(model, X, y, repeats=10, seed=0):
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for col in X.columns:
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].values)
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        out[col] = (np.mean(drops), np.std(drops))
    return pd.DataFrame(out, index=["auc_drop", "std"]).T.sort_values("auc_drop", ascending=False)

print(permutation_importance(model, Xte, yte).round(4).to_string())
```

Now `branch_id` and `age` sit near zero and `late_payments` is clearly needed. Two cautions:

- **Correlated features share credit.** If two columns carry the same information, shuffling one leaves the other, so both look unimportant. Group correlated features and shuffle them together, or drop one and refit.
- **Shuffling makes impossible rows.** A shuffled income next to an unchanged debt ratio can produce combinations that never occur, and the model's answer there is not meaningful. The stronger the correlation, the more this matters.

scikit-learn has the same method as `sklearn.inspection.permutation_importance`; use it in practice, with the scoring metric you care about.

## Partial dependence and ICE curves

Partial dependence asks: if every applicant had this debt ratio, what would the model predict on average? Set the column to each value on a grid, predict for all rows, and average. Individual conditional expectation (ICE) curves keep one line per applicant instead of averaging, which shows whether the effect is the same for everyone.

```python
def ice(model, X, col, grid):
    curves = np.empty((len(X), len(grid)))
    for j, v in enumerate(grid):
        Xg = X.copy(); Xg[col] = v
        curves[:, j] = model.predict_proba(Xg)[:, 1]
    return curves

grid = np.round(np.quantile(Xte["debt_ratio"], [0.05, 0.25, 0.5, 0.75, 0.95]), 2)
sample = Xte.sample(200, random_state=1)
curves = ice(model, sample, "debt_ratio", grid)
print("debt_ratio grid     ", grid)
print("partial dependence  ", curves.mean(axis=0).round(3))
print("ICE spread (p10-p90)", np.percentile(curves, 10, axis=0).round(2), np.percentile(curves, 90, axis=0).round(2))
print("branch_id PD        ", ice(model, sample, "branch_id", [0, 125, 250, 375, 499]).mean(axis=0).round(3))
```

Predicted risk rises with the debt ratio for the average applicant, and the ICE spread shows the level differs a lot between applicants while the direction is shared. For `branch_id` the curve is nearly flat, apart from small wiggles from fitting noise. The grid uses quantiles so that each point has real data around it; partial dependence at values no applicant has is extrapolation, and with correlated features it averages over impossible rows, the same problem as permutation.

## Shapley values: one prediction, shared fairly

For one applicant, we want to split the gap between their score and the average score among the features. Shapley values, from cooperative game theory, are the only split that is fair in a precise sense: a feature's share is its average extra contribution over every order in which the features could be added.

For a feature $i$ among the set $N$ of features, with $v(S)$ the model's expected output when only the features in $S$ are known:

$$\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!\,(|N|-|S|-1)!}{|N|!}\,\big(v(S \cup \{i\}) - v(S)\big)$$

"Only the features in $S$ are known" needs a definition. Here we fix the known features to the applicant's values and average the model over a background sample for the rest (the interventional definition). With five features there are only 32 coalitions, so we can compute it exactly.

```python
from itertools import combinations
from math import factorial

def shapley(model, x, background):
    cols = list(x.index); n = len(cols); cache = {}
    def v(S):
        if S not in cache:
            B = background.copy()
            for c in S: B[c] = x[c]
            cache[S] = model.predict_proba(B)[:, 1].mean()
        return cache[S]
    phi = {}
    for i in cols:
        others = [c for c in cols if c != i]; total = 0.0
        for k in range(n):
            for S in combinations(others, k):
                w = factorial(k) * factorial(n - k - 1) / factorial(n)
                total += w * (v(frozenset(S) | {i}) - v(frozenset(S)))
        phi[i] = total
    return pd.Series(phi), v(frozenset()), v(frozenset(cols))

background = Xtr.sample(150, random_state=2)
applicant = Xte.iloc[np.argmax(model.predict_proba(Xte)[:, 1])]   # the riskiest test applicant
phi, base, pred = shapley(model, applicant, background)
print(applicant.round(2).to_string())
print("\nbase (average score)", round(base, 3), " this applicant", round(pred, 3))
print(phi.sort_values(ascending=False).round(3).to_string())
print("sum of contributions", round(phi.sum(), 3), "= score - base", round(pred - base, 3))
```

The contributions add up exactly to the difference between this applicant's score and the average. That property (efficiency) is what makes Shapley values usable as an account of one decision: nothing is left unexplained, and nothing is counted twice.

Exact computation needs ${2}^{|N|}$ coalitions, which is fine for five features and impossible for 200. The SHAP library (Lundberg and Lee, 2017) approximates it: KernelSHAP samples coalitions for any model, and TreeSHAP computes exact values for tree ensembles in polynomial time by walking the trees.

## From contributions to reason codes

An adverse action notice lists the main reasons a decision went against the applicant. A common practice is to take the features that pushed the score up most and translate each into plain words.

```python
REASONS = {"debt_ratio": "Debt payments are high compared with income",
           "late_payments": "Recent late payments",
           "income": "Income is low",
           "age": "Age", "branch_id": "Branch"}
top = phi[phi > 0].sort_values(ascending=False).head(3)
for f, val in top.items():
    print(f"- {REASONS[f]}  (+{val:.2f} to the risk score)")
```

Check every reason a model produces against policy: here `age` and `branch_id` should never appear as reasons, and if they did, the model, not the notice, would need fixing. Lenders also may not use protected characteristics such as age in ways the law forbids, so a reason list is a compliance check as well as an explanation.

## What explanations are not

- **Not causes.** Shapley values and partial dependence describe the model, not the world. If the model learned that a postcode predicts default, the explanation will say so, even if moving house would change nothing.
- **Not unique.** Interventional and conditional definitions of "only these features known" give different Shapley values when features are correlated. State which one you used.
- **Not tamper-proof.** Researchers have shown that a model can be built to behave badly on real data while giving harmless-looking explanations on the perturbed data explainers create. Explanations support audits; they do not replace them.

:::check
Which statements are right?

- ✓ Permutation importance on held-out data can show that a feature with high impurity importance is not needed at all.
- ✗ If two features are strongly correlated, permutation importance shows both as important.
  It tends to show both as unimportant, because the model can use the other copy while one is shuffled.
- ✓ The Shapley values of one prediction add up to that prediction minus the average prediction.
- ✗ A large Shapley value for debt ratio proves that reducing debt would lower this applicant's real default risk.
  It describes the model's behaviour, not cause and effect in the world.
:::

:::recap What to keep
- Impurity importance measures training fit and favours many-valued features; use permutation importance on held-out data.
- Partial dependence shows the average effect, ICE shows whether it is shared; both extrapolate when features are correlated.
- Shapley values split one prediction fairly and add up exactly; SHAP approximates them at scale; reason codes come from the largest contributions.
- Explanations describe the model, depend on definitions, and can be gamed: say which method and definition you used.
:::

## Exercises

1. Add a copy of `debt_ratio` with a little noise as a sixth feature, refit, and rerun permutation importance. What happens to both columns, and how would grouping them fix it?
2. Draw ICE curves for `late_payments` at 0 to 4 and find applicants whose curves are flatter than the rest. What do they have in common?
3. Rewrite `shapley` to estimate values by sampling 200 random feature orders instead of enumerating coalitions, and compare the estimate with the exact values.

:::checked Sources and further reading
- L. Breiman, [Random Forests](https://doi.org/10.1023/A:1010933404324), Machine Learning, 2001 (permutation importance)
- C. Strobl et al., [Bias in random forest variable importance measures](https://doi.org/10.1186/1471-2105-8-25), BMC Bioinformatics, 2007
- S. Lundberg and S.-I. Lee, [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874), NeurIPS 2017 (SHAP)
- C. Molnar, [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/), free online book
- scikit-learn, [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html) and [Partial dependence and ICE plots](https://scikit-learn.org/stable/modules/partial_dependence.html)
- D. Slack et al., [Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods](https://arxiv.org/abs/1911.02508), AIES 2020
- US CFPB, [Regulation B, 12 CFR 1002.9: notifications of action taken](https://www.consumerfinance.gov/rules-policy/regulations/1002/9/); EU GDPR, [Articles 13 to 15 and 22](https://gdpr-info.eu/art-22-gdpr/)
:::
