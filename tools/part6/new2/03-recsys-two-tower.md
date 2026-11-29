---
title: Recommender Systems II: Two-Tower Retrieval, Ranking, Offline Evaluation and the Popularity Trap
minutes: 75
group: 
lessons: a0223, l2405, a0303
---
:::goals What you will be able to do
- Describe the retrieve, rank and re-rank pipeline that production recommenders use, and why it has stages
- Train a two-tower retrieval model on implicit feedback with in-batch negatives, and fix its popularity bias with the logQ correction
- Evaluate recommendations offline with a time-based split, recall@K and NDCG@K, and say what offline numbers cannot tell you
:::

:::prereq Before you start
- **Needs**: {{NEEDS}}
- **Type**: Lesson (build). **Time**: about 75 minutes.
:::

:::plain The idea in one line
Turn every user and every item into a vector so that a quick nearest-neighbour search finds a few hundred good candidates out of millions, then spend real compute ranking only those, and always compare against "just show what is popular".
:::

## The problem

The bookshop from the previous lesson now has 2,000 customers and 500 titles, and no ratings at all: only what each customer opened, in order. Next year it will have 2 million items, and a page has 100 milliseconds to decide what to show. Scoring every item with a heavy model for every visit is impossible, and a model trained on clicks quietly learns to recommend whatever is already popular.

## Three stages

| Stage | Input | Output | Typical model |
|---|---|---|---|
| Retrieval (candidate generation) | all items | a few hundred candidates | two-tower model plus a vector index; also simple sources such as "popular in your region" |
| Ranking | candidates | a scored list | gradient-boosted trees or a deep network with many features, predicting click, purchase or watch time |
| Re-ranking | scored list | the page | business rules, diversity, freshness, removing items already bought |

YouTube described this split in 2016 (Covington, Adams and Sargin). Retrieval must be cheap per item, so it uses a dot product between a user vector and precomputed item vectors; ranking can afford cross features between this user and this item because it sees only a few hundred.

## Data and an honest split

Implicit feedback: each row is "user opened item" with an order. We hold out each user's most recent interaction and train on everything before it. Splitting at random would let the model learn from a user's future to predict their past, a leak that makes offline numbers look better than anything real users will see.

```python
import numpy as np, pandas as pd, torch
torch.manual_seed(0)
rng = np.random.default_rng(5)
U, I, K = 2000, 500, 6
P = rng.normal(0, 1, (U, K)); Q = rng.normal(0, 1, (I, K))
popularity_boost = rng.normal(0, 1.0, I)                  # some books are simply more popular
events = []
for u in range(U):
    logits = P[u] @ Q.T / 1.5 + popularity_boost
    probs = np.exp(logits - logits.max()); probs /= probs.sum()
    for t, i in enumerate(rng.choice(I, size=rng.integers(8, 30), replace=False, p=probs)):
        events.append((u, int(i), t))
E = pd.DataFrame(events, columns=["user", "item", "t"])
test = E.sort_values("t").groupby("user").tail(1)          # each user's latest interaction
train = E.drop(test.index)
history = train.groupby("user").item.apply(list).to_dict()
print(len(E), "interactions;", len(test), "users to evaluate")
```

## Metrics

For each user, rank all items they have not interacted with and look for the held-out item in the top K.

- **Recall@K**: the share of users whose next item appears in their top K.
- **NDCG@K**: the same, but a hit at position 1 counts more than a hit at position 10 (gain ${1}/\log_2(\text{position}+1)$).

```python
def evaluate(score_fn, K=10):
    rec, ndcg = [], []
    for u, target in zip(test.user, test.item):
        s = score_fn(u).astype(float).copy(); s[history[u]] = -np.inf     # never recommend what they already opened
        top = np.argpartition(-s, K)[:K]; top = top[np.argsort(-s[top])]
        hit = np.flatnonzero(top == target)
        rec.append(len(hit) > 0); ndcg.append(1 / np.log2(hit[0] + 2) if len(hit) else 0.0)
    return {"recall@10": round(float(np.mean(rec)), 3), "ndcg@10": round(float(np.mean(ndcg)), 3)}

counts = np.bincount(train.item, minlength=I).astype(float)
print("most popular        ", evaluate(lambda u: counts))
print("random              ", evaluate(lambda u: np.random.default_rng(u).random(I)))
```

The popularity list is the baseline every recommender must beat; it is surprisingly strong, and in many real products a new model's first offline result is that it loses to it.

## A two-tower model

The user tower turns a history into a vector: here, the average of the embeddings of the items the user opened, passed through a small network. The item tower is an embedding per item. Both vectors are normalised, and the score is their dot product. Because the user tower reads the history rather than a user id, a brand-new user with three clicks gets a vector immediately.

Training uses in-batch negatives: in a batch of 256 (history, next item) pairs, each history should score its own next item above the other 255 items in the batch, a softmax over the batch. It needs no separate negative sampling, which is why it is the standard recipe.

```python
class TwoTower(torch.nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.hist = torch.nn.EmbeddingBag(I, d, mode="mean")
        self.user_mlp = torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.ReLU(), torch.nn.Linear(d, d))
        self.items = torch.nn.Embedding(I, d)
    def user(self, flat, offsets): return torch.nn.functional.normalize(self.user_mlp(self.hist(flat, offsets)), dim=-1)
    def item(self, ids): return torch.nn.functional.normalize(self.items(ids), dim=-1)

pairs = [([x for j, x in enumerate(h) if j != k], t) for h in history.values() for k, t in enumerate(h) if len(h) > 1]
logq = torch.tensor(np.log(counts / counts.sum() + 1e-9), dtype=torch.float32)

def train_two_tower(correct, epochs=6, temperature=0.1):
    torch.manual_seed(0); m = TwoTower(); opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for epoch in range(epochs):
        order = np.random.default_rng(epoch).permutation(len(pairs))
        for b in range(0, len(pairs), 256):
            batch = [pairs[j] for j in order[b:b + 256]]
            flat = torch.tensor([x for h, _ in batch for x in h])
            offsets = torch.tensor(np.cumsum([0] + [len(h) for h, _ in batch[:-1]]))
            target = torch.tensor([t for _, t in batch])
            logits = m.user(flat, offsets) @ m.item(target).T / temperature
            if correct: logits = logits - logq[target][None, :]      # logQ correction
            loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(batch)))
            opt.zero_grad(); loss.backward(); opt.step()
    return m

@torch.no_grad()
def scorer(m):
    item_vecs = m.item(torch.arange(I)).numpy()
    @torch.no_grad()
    def score(u): return (m.user(torch.tensor(history[u]), torch.tensor([0])).numpy() @ item_vecs.T)[0]
    return score

plain = train_two_tower(correct=False)
print("two-tower, in-batch negatives        ", evaluate(scorer(plain)))
fixed = train_two_tower(correct=True)
print("two-tower, with logQ correction      ", evaluate(scorer(fixed)))
```

## The popularity trap, and its fix

The uncorrected model only matches the popularity list, though it is a much richer model. The cause is the negatives. An item appears in a batch as often as people interact with it, so popular items are used as negatives far more often than rare ones, and the model learns to push them down: it ends up scoring something close to "how much more than its popularity does this user like this item". Yi et al. (2019) correct this by subtracting the log of each item's sampling probability from its logit during training, so the softmax behaves as if negatives were drawn uniformly. One line of code more than doubles recall here.

The lesson generalises: in recommendation, the data you train on is shaped by what you showed before, so popularity and exposure leak into every signal, and a fix has to be deliberate.

## Retrieval at scale

With 2 million items you cannot compute every dot product per request. Item vectors are precomputed and put in an approximate nearest-neighbour index (HNSW graphs, or quantised indexes such as FAISS IVF-PQ or ScaNN), which returns the top few hundred in a few milliseconds at the cost of missing a small share of true neighbours. Measure that recall loss against an exact search on a sample.

## Re-ranking for a better page

Ranking by score alone often fills a page with near-duplicates. Maximal marginal relevance (MMR) picks items one at a time, trading score against similarity to what is already on the page.

```python
def mmr(scores, vecs, k=5, lam=0.7, pool=50):
    cand = list(np.argsort(-scores)[:pool]); picked = []
    while cand and len(picked) < k:
        def value(i): return lam * scores[i] - (1 - lam) * max((vecs[i] @ vecs[j] for j in picked), default=0)
        best = max(cand, key=value); picked.append(int(best)); cand.remove(best)
    return picked

with torch.no_grad(): item_vecs = fixed.item(torch.arange(I)).numpy()
s = scorer(fixed)(3); s[history[3]] = -np.inf
plain_top = [int(i) for i in np.argsort(-s)[:5]]
diverse_top = mmr(s, item_vecs)
sim = lambda L: round(float(np.mean([item_vecs[a] @ item_vecs[b] for a in L for b in L if a < b])), 3)
print("by score:", plain_top, "average similarity", sim(plain_top))
print("with MMR:", diverse_top, "average similarity", sim(diverse_top))
```

## What offline numbers cannot tell you

- **Feedback loops.** Users can only click what you show. A model trained on last month's clicks learns last month's model, and exposure narrows over time. Reserve some traffic for exploration (randomised slots or a bandit) so the data keeps covering items the model is unsure about.
- **Cold start.** New items have no interactions and no embedding. Feed item features (category, author, text embedding) into the item tower so new items get a vector, and give them guaranteed exposure for a while.
- **Offline and online disagree.** Recall@10 on held-out clicks is a proxy. The decision to ship comes from an online A/B test on the metric the business cares about (purchases, long-term retention), with guardrails for diversity and for sellers' fairness of exposure.

:::check
Which statements are right?

- ✓ A random train/test split of interactions can leak a user's future behaviour into training.
- ✗ In-batch negatives sample every item with equal probability.
  Items appear in a batch in proportion to their popularity, which is why the logQ correction exists.
- ✓ Because this user tower reads the history, a new user with a few clicks gets a vector without retraining.
- ✗ A higher offline recall@10 guarantees more sales after launch.
  Offline metrics are proxies; an online test decides.
:::

:::recap What to keep
- Retrieve cheaply with vectors and an ANN index, rank a few hundred candidates with a rich model, then re-rank for the page.
- Split by time, report recall@K and NDCG@K, and always include the popularity baseline.
- In-batch negatives are popularity-sampled: correct with logQ, or the model fights popularity instead of learning taste.
- Plan for feedback loops, cold start and online testing from the start.
:::

## Exercises

1. Train with temperature 0.05 and 0.5. How do recall and the share of popular items in the top 10 change?
2. Add a "recently popular" retrieval source and merge its top 50 with the two-tower top 50 before evaluating. Does the union help recall@10 after a simple re-score?
3. Simulate an item launched today: remove all its training interactions, give it the average of the embeddings of five items by the same "author" (pick five random items), and see where it ranks for users who later opened it.

:::checked Sources and further reading
- P. Covington, J. Adams and E. Sargin, [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190), RecSys 2016
- X. Yi et al., [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996), RecSys 2019 (logQ correction)
- J. Carbonell and J. Goldstein, [The Use of MMR, Diversity-Based Reranking](https://doi.org/10.1145/290941.291025), SIGIR 1998
- W. Krichene and S. Rendle, [On Sampled Metrics for Item Recommendation](https://doi.org/10.1145/3394486.3403226), KDD 2020
- Y. Malkov and D. Yashunin, [Efficient and robust approximate nearest neighbor search using HNSW graphs](https://arxiv.org/abs/1603.09320), 2016
:::
