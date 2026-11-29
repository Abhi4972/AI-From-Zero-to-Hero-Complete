---
title: Recommender Systems I: Collaborative Filtering, Item-to-Item Similarity and Matrix Factorization from Scratch
minutes: 70
group: 
lessons: a0206, a0209, a0210
---
:::goals What you will be able to do
- Explain how a recommender learns from what people did, without knowing anything about the items
- Build three rating predictors from scratch, each better than the last: biases, item-to-item similarity, and matrix factorization trained with SGD
- Say what explicit and implicit feedback are, and why a sparse ratings matrix needs regularisation
:::

:::prereq Before you start
- **Needs**: {{NEEDS}}
- **Type**: Lesson (build). **Time**: about 70 minutes.
:::

:::plain The idea in one line
People who agreed in the past tend to agree again, so you can predict what someone will think of an item from what similar people thought of it, and compress all those tastes into a few hidden numbers per person and per item.
:::

## The problem

An online bookshop has 300 titles and 600 regular customers. Each customer has rated a few dozen books. The shop wants to show each customer the books they are most likely to rate highly, and it knows nothing about the books except who rated them and how. That is collaborative filtering: the crowd's behaviour is the only feature.

## The data

The ratings below are synthetic, generated from hidden tastes so we can check what the methods recover. Like real ratings data, most of the matrix is empty.

```python
import numpy as np, pandas as pd
rng = np.random.default_rng(3)
U, I, K = 600, 300, 4                                     # users, items, hidden taste dimensions
P = rng.normal(0, 0.7, (U, K)); Q = rng.normal(0, 0.7, (I, K))
user_bias = rng.normal(0, 0.4, U); item_bias = rng.normal(0, 0.5, I)
rows = []
for u in range(U):
    for i in rng.choice(I, size=rng.integers(15, 70), replace=False):
        r = 3.4 + user_bias[u] + item_bias[i] + P[u] @ Q[i] + rng.normal(0, 0.5)
        rows.append((u, int(i), float(np.clip(np.round(r), 1, 5))))
R = pd.DataFrame(rows, columns=["user", "item", "rating"])
print(len(R), "ratings;", round(len(R) / (U * I) * 100, 1), "% of the user x item matrix is filled")

test = R.sample(frac=0.2, random_state=0); train = R.drop(test.index)
rmse = lambda pred: round(float(np.sqrt(np.mean((np.clip(pred, 1, 5) - test.rating.values) ** 2))), 3)
mu = train.rating.mean()
print("predict the average for everything: RMSE", rmse(np.full(len(test), mu)))
```

We hold out 20% of ratings and measure root mean squared error (RMSE) on them: the typical size of a prediction's mistake in stars.

## Step 1: biases

Some people rate everything high; some books are liked by nearly everyone. A baseline that knows only these two facts already beats the global average. The extra `10` in each denominator shrinks the bias of users and items with few ratings towards zero, a simple form of regularisation.

```python
b_u = np.zeros(U); b_i = np.zeros(I)
for _ in range(10):                                        # alternate: fit item biases, then user biases
    r = train.rating - mu - b_u[train.user]
    b_i = (r.groupby(train.item).sum() / (train.groupby("item").size() + 10)).reindex(range(I), fill_value=0).values
    r = train.rating - mu - b_i[train.item]
    b_u = (r.groupby(train.user).sum() / (train.groupby("user").size() + 10)).reindex(range(U), fill_value=0).values
baseline = lambda u, i: mu + b_u[u] + b_i[i]
print("biases: RMSE", rmse(baseline(test.user.values, test.item.values)))
```

## Step 2: item-to-item similarity

Two books are similar if the same people liked them more than expected. Take each rating's surprise (rating minus baseline), compare items by the cosine of their surprise vectors, and predict a user's surprise for a new book from their surprises on the most similar books they have rated. Amazon described this item-to-item approach in 2003; it scales because item similarities change slowly and can be computed offline.

```python
M = np.zeros((U, I)); mask = np.zeros((U, I), bool)
M[train.user, train.item] = train.rating - baseline(train.user.values, train.item.values)
mask[train.user, train.item] = True
norms = np.linalg.norm(M, axis=0) + 1e-9
S = (M.T @ M) / np.outer(norms, norms)                     # item x item cosine similarity
np.fill_diagonal(S, 0)

def knn_predict(u, i, k=20):
    rated = np.flatnonzero(mask[u])
    top = rated[np.argsort(-S[i, rated])[:k]]
    w = S[i, top]
    return baseline(u, i) + (w @ M[u, top]) / (np.abs(w).sum() + 1e-9)

pred = np.array([knn_predict(u, i) for u, i in zip(test.user, test.item)])
print("item-to-item, k=20: RMSE", rmse(pred))
```

## Step 3: matrix factorization

Instead of comparing items pairwise, give every user and every item a short vector of hidden factors, and predict a rating as baseline plus the dot product of the two vectors. Factors are learned, not named: one might end up tracking "literary versus plot-driven", another "long versus short", but nobody chose them. This is the model that dominated the Netflix Prize (Koren, Bell and Volinsky, 2009).

$$\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i, \qquad \min \sum_{(u,i)} (r_{ui} - \hat r_{ui})^2 + \lambda\big(b_u^2 + b_i^2 + \lVert p_u\rVert^2 + \lVert q_i\rVert^2\big)$$

Stochastic gradient descent visits each known rating, computes the error, and nudges the four parameters involved. The penalty $\lambda$ matters: with 8 factors per user and only 15 ratings for some users, an unregularised model memorises them.

```python
def train_mf(train, k=8, epochs=25, lr=0.01, reg=0.05, seed=0):
    r = np.random.default_rng(seed)
    p = r.normal(0, 0.1, (U, k)); q = r.normal(0, 0.1, (I, k)); bu = np.zeros(U); bi = np.zeros(I)
    data = train[["user", "item", "rating"]].values
    for epoch in range(epochs):
        r.shuffle(data)
        for u, i, y in data:
            u, i = int(u), int(i)
            err = y - (mu + bu[u] + bi[i] + p[u] @ q[i])
            bu[u] += lr * (err - reg * bu[u]); bi[i] += lr * (err - reg * bi[i])
            pu = p[u].copy()
            p[u] += lr * (err * q[i] - reg * p[u]); q[i] += lr * (err * pu - reg * q[i])
    return p, q, bu, bi

p, q, mbu, mbi = train_mf(train)
uu, ii = test.user.values, test.item.values
pred = mu + mbu[uu] + mbi[ii] + np.sum(p[uu] * q[ii], axis=1)
print("matrix factorization, 8 factors: RMSE", rmse(pred))
```

| Method | What it knows |
|---|---|
| Global average | nothing |
| Biases | who rates high, what is liked |
| Item-to-item | which items people react to alike |
| Matrix factorization | a compact taste profile for each user and item |

## From predicted ratings to a list

A recommender shows a ranked list, not a rating. Score every unrated item for a user and take the top few. The learned item vectors also give "more like this" for free: nearby vectors are books the same people enjoy.

```python
u = 7
seen = set(train.item[train.user == u])
scores = mu + mbu[u] + mbi + q @ p[u]
top = [int(i) for i in np.argsort(-scores) if i not in seen][:5]
print("top 5 for user", u, ":", top, "predicted", np.round(scores[top], 2))
qn = q / np.linalg.norm(q, axis=1, keepdims=True)
print("books most like book 42:", [int(i) for i in np.argsort(-(qn @ qn[42]))[1:6]])
```

## Explicit and implicit feedback

Stars are explicit feedback, and rare: most customers never rate. Clicks, views, purchases and listening time are implicit feedback, plentiful but one-sided: a missing click may mean "not interested" or "never saw it". Hu, Koren and Volinsky (2008) adapted matrix factorization to this by treating every user-item pair as a weak preference with a confidence that grows with the amount of interaction, solved with alternating least squares. Most production recommenders today learn from implicit feedback, and the next lesson builds one.

Ratings are also not missing at random: people rate what they chose to read, and they choose what they expect to like. A model trained on observed ratings learns that world, which is one reason offline RMSE and real-world usefulness often disagree.

:::check
Which statements are right?

- ✓ Collaborative filtering can recommend a book without any description of the book.
- ✗ Matrix factorization assigns a named meaning, such as "genre", to each factor before training.
  The factors are learned from the ratings; any meaning is read into them afterwards.
- ✓ Without regularisation, users with few ratings get factor vectors that fit those few ratings exactly and generalise badly.
- ✗ A user who has not clicked an item has told the system they dislike it.
  With implicit feedback, a missing interaction is ambiguous: the user may never have seen the item.
:::

:::recap What to keep
- Start with biases; they are cheap and strong.
- Item-to-item similarity on rating surprises is simple, explainable and scales offline.
- Matrix factorization learns a few hidden factors per user and item; regularisation is essential on sparse data.
- Real systems mostly learn from implicit feedback, where missing does not mean negative.
:::

## Exercises

1. Train matrix factorization with `reg=0` and with `reg=0.2`. Plot test RMSE against epochs for both. Where does each overfit or underfit?
2. Change `k` in `knn_predict` to 5, 50 and 200. Why does the error first fall, then rise?
3. Find the users with fewer than 20 training ratings and compute RMSE for them alone with each method. Which method handles thin histories best, and why?

:::checked Sources and further reading
- Y. Koren, R. Bell and C. Volinsky, [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263), IEEE Computer, 2009
- B. Sarwar et al., [Item-based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071), WWW 2001
- G. Linden, B. Smith and J. York, [Amazon.com Recommendations: Item-to-Item Collaborative Filtering](https://doi.org/10.1109/MIC.2003.1167344), IEEE Internet Computing, 2003
- Y. Hu, Y. Koren and C. Volinsky, [Collaborative Filtering for Implicit Feedback Datasets](https://doi.org/10.1109/ICDM.2008.22), ICDM 2008
:::
