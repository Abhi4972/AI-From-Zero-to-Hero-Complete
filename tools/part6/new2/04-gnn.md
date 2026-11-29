---
title: Graph Neural Networks: Message Passing, GCN and GraphSAGE from Scratch
minutes: 70
group: 
lessons: a0302, a0303, l2405
---
:::goals What you will be able to do
- Explain message passing: how a node's representation is built from its neighbours, and why the same weights work for any graph size
- Implement a graph convolutional network (GCN) and a GraphSAGE layer in PyTorch, and show they beat a model that ignores the edges
- Recognise over-smoothing, choose a depth, and name where graph models are used in industry
:::

:::prereq Before you start
- **Needs**: {{NEEDS}}
- **Type**: Lesson (build). **Time**: about 70 minutes.
:::

:::plain The idea in one line
In a graph, who you are connected to says a lot about you, so let each node repeatedly blend its own features with its neighbours', using one shared set of weights, and a few rounds later every node's vector reflects its neighbourhood.
:::

## The problem

A payments company has 300 accounts and knows which ones send money to each other. It has labelled 30 accounts as belonging to one of three customer segments and wants to label the rest. Each account's own features are weak, but accounts mostly transact within their segment. A model that looks at each account alone throws away the strongest signal: the connections.

Images and text have a fixed shape: a pixel has 8 neighbours, a word has one before and one after. A graph does not: one node has 2 neighbours, another 40, and there is no natural order. A model for graphs must take any number of neighbours, and give the same answer however the nodes are numbered.

## A graph with communities

We generate a stochastic block model: three groups of 100 nodes, dense links inside a group, sparse links between groups. Node features are noisy, with only a faint hint of the group.

```python
import numpy as np, torch, networkx as nx
rng = np.random.default_rng(0); torch.manual_seed(0)
sizes = [100, 100, 100]
G = nx.stochastic_block_model(sizes, [[0.08 if a == b else 0.008 for b in range(3)] for a in range(3)], seed=1)
N = G.number_of_nodes(); y = np.repeat([0, 1, 2], sizes)
centers = rng.normal(0, 1, (3, 16))                        # one hidden "profile" per group
X = centers[y] * 0.35 + rng.normal(0, 1, (N, 16))        # weak signal, lots of noise
A = nx.to_numpy_array(G)
labelled = np.zeros(N, bool); labelled[rng.choice(N, 30, replace=False)] = True
print(N, "nodes,", G.number_of_edges(), "edges, average degree", round(2 * G.number_of_edges() / N, 1), "; labelled:", labelled.sum())

Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
def fit(model, steps=200):
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(steps):
        model.train(); loss = torch.nn.functional.cross_entropy(model(Xt)[labelled], yt[labelled])
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); pred = model(Xt).argmax(1).numpy()
    return round(float((pred[~labelled] == y[~labelled]).mean()), 3)

class MLP(torch.nn.Module):                                # ignores the edges
    def __init__(self): super().__init__(); self.a = torch.nn.Linear(16, 32); self.b = torch.nn.Linear(32, 3)
    def forward(self, x): return self.b(torch.nn.functional.dropout(torch.relu(self.a(x)), 0.5, self.training))
torch.manual_seed(0)
print("MLP on node features only: accuracy on unlabelled nodes", fit(MLP()))
```

## Message passing

Every graph neural network layer does the same three things for every node at once:

1. **Message**: each neighbour sends a vector, usually its current representation passed through a learned linear map.
2. **Aggregate**: combine the messages with an operation that ignores order and accepts any count: sum, mean or max.
3. **Update**: mix the aggregate with the node's own vector, then apply a non-linearity.

The weights are shared by all nodes, like a convolution's kernel is shared by all pixels, so the number of parameters does not depend on the size of the graph. After one layer a node knows its neighbours; after two, its neighbours' neighbours.

## GCN: the normalised average

Kipf and Welling's graph convolutional network (2017) writes one layer as a matrix product. Add self-loops so each node keeps its own features, then normalise so that high-degree nodes do not dominate:

$$H^{(l+1)} = \sigma\!\left(\hat D^{-1/2} (A + I)\, \hat D^{-1/2}\, H^{(l)} W^{(l)}\right)$$

where $\hat D$ is the diagonal matrix of node degrees in $A+I$. The normalised matrix is computed once.

```python
A_hat = A + np.eye(N); d = A_hat.sum(1)
A_norm = torch.tensor(A_hat / np.sqrt(np.outer(d, d)), dtype=torch.float32)

class GCN(torch.nn.Module):
    def __init__(self, layers=2, hidden=32):
        super().__init__()
        dims = [16] + [hidden] * (layers - 1) + [3]
        self.lins = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
    def forward(self, x):
        for k, lin in enumerate(self.lins):
            x = A_norm @ lin(x)                            # transform, then average over neighbours (and self)
            if k < len(self.lins) - 1:
                x = torch.nn.functional.dropout(torch.relu(x), 0.5, self.training)
        return x

torch.manual_seed(0)
print("GCN, 2 layers: accuracy on unlabelled nodes", fit(GCN(2)))
```

With the same 30 labels, the GCN classifies nearly every node correctly, because averaging over neighbours cancels the noise in each node's own features and spreads the labels' information along the edges.

## Over-smoothing: deeper is not better

Each layer averages over neighbours. Repeat it enough and every node in a connected graph converges to nearly the same vector, and the classes can no longer be told apart. You can see it without any training: apply the normalised adjacency repeatedly and measure how similar the nodes become.

```python
H = torch.tensor(X, dtype=torch.float32)
for k in [1, 2, 4, 8, 16, 32, 64]:
    Hk = torch.linalg.matrix_power(A_norm, k) @ H
    Hn = torch.nn.functional.normalize(Hk, dim=1)
    print(f"{k:3d} rounds of averaging: mean cosine similarity between nodes {float((Hn @ Hn.T).mean()):.2f}")
for layers in [1, 2, 4, 8, 16]:
    torch.manual_seed(0); print(f"GCN with {layers:2d} layers: accuracy {fit(GCN(layers))}")
```

Two to four layers is the usual range. When a task needs information from far away, practitioners add residual connections, jumping knowledge (combining outputs from every layer), or attention that can choose which neighbours matter.

## GraphSAGE: separate self and neighbours, and sample

GraphSAGE (Hamilton, Ying and Leskovec, 2017) makes two changes that matter at scale. It keeps the node's own vector separate from the neighbour aggregate, so a node is not drowned by its neighbours, and it samples a fixed number of neighbours per node, so a node with a million followers costs the same as one with ten. Because it learns a function of a neighbourhood rather than an embedding per node, it applies to nodes and graphs it never saw in training. Pinterest's PinSage ran this idea on a graph of billions of pins.

```python
def neighbour_mean(H, A, sample=None, seed=0):
    r = np.random.default_rng(seed); rows = []
    for v in range(A.shape[0]):
        nb = np.flatnonzero(A[v])
        if sample and len(nb) > sample: nb = r.choice(nb, sample, replace=False)
        rows.append(H[nb].mean(0) if len(nb) else torch.zeros(H.shape[1]))
    return torch.stack(rows)

class SAGE(torch.nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.self1, self.nb1 = torch.nn.Linear(16, hidden), torch.nn.Linear(16, hidden)
        self.self2, self.nb2 = torch.nn.Linear(hidden, 3), torch.nn.Linear(hidden, 3)
        self.A, self.sample = A, 5
    def forward(self, x):
        h = torch.relu(self.self1(x) + self.nb1(neighbour_mean(x, self.A, self.sample)))
        h = torch.nn.functional.dropout(h, 0.5, self.training)
        return self.self2(h) + self.nb2(neighbour_mean(h, self.A, self.sample))

torch.manual_seed(0); sage = SAGE()
print("GraphSAGE, 5 sampled neighbours: accuracy", fit(sage, steps=120))

G2 = nx.stochastic_block_model(sizes, [[0.08 if a == b else 0.008 for b in range(3)] for a in range(3)], seed=7)
X2 = centers[y] * 0.35 + rng.normal(0, 1, (N, 16))       # new accounts, same kind of behaviour
sage.A = nx.to_numpy_array(G2); sage.eval()
with torch.no_grad(): pred = sage(torch.tensor(X2, dtype=torch.float32)).argmax(1).numpy()
print("same weights on a new graph it never saw: accuracy", round(float((pred == y).mean()), 3))
```

The last lines build a second graph with the same kind of structure but different nodes and edges, and apply the trained weights unchanged. That is what "inductive" means: new users, new transactions and new molecules get representations without retraining.

## Beyond node labels

- **Graph classification**: pool all node vectors into one (sum or mean, called a readout) and classify the whole graph, for example whether a molecule is toxic.
- **Link prediction**: score a pair of nodes by the dot product of their vectors, for example "will these two accounts transact?" or "will this user buy this item?".
- **Attention over neighbours**: graph attention networks (GAT) learn a weight per edge instead of a fixed average.

In industry, graph models are used for fraud rings and money-laundering networks (fraudsters connect to each other), recommendations over user-item graphs, drug and materials discovery over molecular graphs, and traffic and delivery-time prediction over road networks. Libraries such as PyTorch Geometric and DGL provide fast sparse versions of every layer here.

:::check
Which statements are right?

- ✓ A GCN layer has the same number of parameters for a graph of 300 nodes and one of 3 million.
- ✗ Adding more GCN layers always helps, because each layer sees further.
  Repeated averaging makes node vectors converge (over-smoothing); accuracy here collapses at 16 layers.
- ✓ GraphSAGE can produce a vector for a node added after training, from that node's features and neighbours.
- ✗ Message passing depends on the order in which a node's neighbours are listed.
  The aggregation (sum, mean, max) ignores order by design.
:::

:::recap What to keep
- Message passing: neighbours send messages, an order-free aggregate combines them, an update mixes in the node's own vector; weights are shared.
- GCN: normalised averaging over neighbours plus self-loops; strong when connected nodes tend to share labels.
- Keep GNNs shallow (2 to 4 layers) to avoid over-smoothing; GraphSAGE separates self from neighbours and samples for scale and new nodes.
:::

## Exercises

1. Raise the between-group probability from 0.008 to 0.04, so edges carry less information. How do the MLP and the GCN compare now?
2. Replace the mean in `neighbour_mean` with a max and with a sum. Which is most robust when degrees vary a lot?
3. Turn the GCN into a link predictor: hide 10% of edges, train node vectors so connected pairs score higher than random pairs, and report how often a hidden edge outscores a random non-edge.

:::checked Sources and further reading
- T. Kipf and M. Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), ICLR 2017
- W. Hamilton, R. Ying and J. Leskovec, [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216), NeurIPS 2017 (GraphSAGE)
- R. Ying et al., [Graph Convolutional Neural Networks for Web-Scale Recommender Systems](https://arxiv.org/abs/1806.01973), KDD 2018 (PinSage)
- P. Veličković et al., [Graph Attention Networks](https://arxiv.org/abs/1710.10903), ICLR 2018
- Q. Li, Z. Han and X.-M. Wu, [Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning](https://arxiv.org/abs/1801.07606), AAAI 2018 (over-smoothing)
- [PyTorch Geometric documentation](https://pytorch-geometric.readthedocs.io/)
:::
