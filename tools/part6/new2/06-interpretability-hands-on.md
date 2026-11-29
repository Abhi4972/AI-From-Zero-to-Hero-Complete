---
title: Mechanistic Interpretability Hands-On: Attention Patterns, Logit Lens, Activation Patching, Probes and Sparse Autoencoders
minutes: 80
group: 
lessons: l1111, a0702, a0703
---
:::goals What you will be able to do
- Open up a small trained transformer and find the circuit it uses, with attention patterns, the logit lens and activation patching
- Train linear probes to see at which layer a piece of information becomes readable
- Explain superposition and train a sparse autoencoder that recovers more features than the layer has dimensions
:::

:::prereq Before you start
- **Needs**: {{NEEDS}}
- **Type**: Lesson (build). **Time**: about 80 minutes.
:::

:::plain The idea in one line
A trained network is a program nobody wrote; interpretability reads it the way you would debug unfamiliar code: watch what each part attends to, read off what each layer already "knows", and swap internal values between runs to see which ones the answer depends on.
:::

## The problem

The earlier lesson on interpretability and alignment explained why we want to look inside models. This lesson does it. Real frontier models are too big to dissect here, so we train a tiny transformer for a few seconds on a task whose solution we can guess, then use the same four tools researchers use on large models, and check that each one tells a consistent story.

## A tiny model with a job

The task is a lookup: the prompt lists four key-value pairs, then `?` and a key, and the model must output that key's value, as in `c 5 a 2 f 7 b 0 ? a → 2`. Every next-token prediction a language model makes involves this kind of retrieval from context.

```python
import torch, numpy as np
torch.manual_seed(0)
NK, NV, PAIRS = 8, 8, 4                                   # 8 keys, 8 values, 4 pairs per prompt
VOCAB, ASK = NK + NV + 1, NK + NV                         # token ids: keys 0-7, values 8-15, "?" 16
T = PAIRS * 2 + 2

def batch(n, seed):
    g = torch.Generator().manual_seed(seed)
    keys = torch.stack([torch.randperm(NK, generator=g)[:PAIRS] for _ in range(n)])
    vals = torch.randint(0, NV, (n, PAIRS), generator=g) + NK
    x = torch.empty(n, T, dtype=torch.long); x[:, 0:2 * PAIRS:2] = keys; x[:, 1:2 * PAIRS:2] = vals
    pick = torch.randint(0, PAIRS, (n,), generator=g)
    x[:, -2] = ASK; x[:, -1] = keys[torch.arange(n), pick]
    return x, vals[torch.arange(n), pick], 2 * pick + 1      # prompt, answer, position of the answer in the prompt

class Block(torch.nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        self.att = torch.nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d))
    def forward(self, h, mask):
        a, w = self.att(self.ln1(h), self.ln1(h), self.ln1(h), attn_mask=mask, average_attn_weights=False)
        h = h + a
        return h + self.mlp(self.ln2(h)), w

class Tiny(torch.nn.Module):
    def __init__(self, d=64, layers=2, heads=2):
        super().__init__()
        self.emb, self.pos = torch.nn.Embedding(VOCAB, d), torch.nn.Parameter(torch.randn(T, d) * 0.1)
        self.blocks = torch.nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.lnf, self.unembed = torch.nn.LayerNorm(d), torch.nn.Linear(d, VOCAB, bias=False)
        self.mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    def forward(self, x, patch=None):
        """Returns logits, the residual stream after each block, and attention weights.
        patch = {layer: (positions, values)} overwrites the residual stream at those positions."""
        h = self.emb(x) + self.pos; resid, att = [], []
        for layer in range(len(self.blocks) + 1):
            if patch and layer in patch:
                pos, val = patch[layer]; h = h.clone(); h[torch.arange(len(x)), pos] = val
            resid.append(h)
            if layer < len(self.blocks):
                h, w = self.blocks[layer](h, self.mask); att.append(w)
        return self.unembed(self.lnf(h)), resid, att

model = Tiny(); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
for step in range(400):
    x, y, _ = batch(256, seed=step)
    loss = torch.nn.functional.cross_entropy(model(x)[0][:, -1], y)
    opt.zero_grad(); loss.backward(); opt.step()
model.eval()
x, y, where = batch(500, seed=10_000)                    # held-out prompts
with torch.no_grad(): logits, resid, att = model(x)
print("accuracy on new prompts:", (logits[:, -1].argmax(-1) == y).float().mean().item())
```

## Tool 1: attention patterns

Attention weights say where each position reads from. Look at the last position (the queried key) in each layer, and at what the value positions read in layer 1.

```python
n = torch.arange(len(x))
for layer, w in enumerate(att, start=1):
    for head in range(w.shape[1]):
        to_answer = w[n, head, -1, where].mean().item()
        to_own_key = w[:, head, 1:2 * PAIRS:2, 0:2 * PAIRS:2].diagonal(dim1=-2, dim2=-1).mean().item()
        print(f"layer {layer} head {head}: last position -> the answer's value token {to_answer:.2f};"
              f"  each value token -> the key just before it {to_own_key:.2f}")
```

Layer 2's heads put nearly all of the last position's attention on the value that belongs to the asked key. Layer 1's heads spread the last position's attention over all values, but each value token looks back at its own key: a previous-token pattern that stamps every value with the key it belongs to, so layer 2 can find it. The same two-step circuit, a previous-token head feeding a lookup head, is how induction heads let real language models copy from context (Olsson et al., 2022).

Attention patterns show where information could flow, not that it matters. The next tools test that.

## Tool 2: the logit lens

Every layer adds to one shared residual stream, and the model reads its answer off the last one through the final layer norm and unembedding. The logit lens (nostalgebraist, 2020) applies that same readout to earlier layers: what would the model say if it stopped here?

```python
with torch.no_grad():
    for layer, h in enumerate(resid):
        p = torch.softmax(model.unembed(model.lnf(h[:, -1])), -1)[n, y].mean().item()
        print(f"read out after {layer} blocks: probability of the right answer {p:.3f}")
```

The right answer is near chance at the start and after block 1, and appears in block 2, consistent with the attention story. On large models the logit lens is noisier, and tuned variants learn a small correction per layer.

## Tool 3: activation patching

To test which internal values the answer depends on, run the model on a corrupted prompt where the asked key's value is changed, then copy one activation from the clean run into the corrupted run and see whether the clean answer comes back. If restoring one position at one layer restores the answer, that activation carried the information.

```python
corrupt = x.clone(); corrupt[n, where] = (x[n, where] - NK + 1) % NV + NK     # change the answer's value token
def p_clean(out): return torch.softmax(out[:, -1], -1)[n, y].mean().item()
with torch.no_grad():
    print("corrupted prompt, probability of the clean answer:", round(p_clean(model(corrupt)[0]), 3))
    other = (where + 2) % (2 * PAIRS)                                       # some other value position
    last = torch.full_like(where, T - 1)
    for layer in range(3):
        row = {name: round(p_clean(model(corrupt, patch={layer: (pos, resid[layer][n, pos])})[0]), 2)
               for name, pos in [("answer's value position", where), ("another value position", other), ("last position", last)]}
        print(f"patch after {layer} blocks:", row)
```

Before block 2, the answer lives at the value's own position, and patching anywhere else does nothing. After block 2, it lives at the last position. Patching located the information and showed it moving, which attention patterns alone could only suggest. Researchers use the same method, often called causal tracing, to find where large models store facts (Meng et al., 2022).

## Tool 4: linear probes

A probe is a small classifier trained on a layer's activations to predict some property. If a linear probe succeeds, the information is linearly readable at that layer.

```python
from sklearn.linear_model import LogisticRegression
xtr, ytr, _ = batch(3000, seed=20_000)
with torch.no_grad(): _, rtr, _ = model(xtr)
for layer in range(3):
    probe = LogisticRegression(max_iter=2000).fit(rtr[layer][:, -1].numpy(), ytr.numpy())
    print(f"probe for the answer at the last position, after {layer} blocks: accuracy {probe.score(resid[layer][:, -1].numpy(), y.numpy()):.2f}")
```

A probe shows information is present, not that the model uses it: a powerful enough probe can extract things the model ignores. That is why probes are paired with interventions like patching.

## Superposition and sparse autoencoders

In large models, single neurons rarely mean one thing. A leading explanation is superposition: a layer with $d$ dimensions can represent many more than $d$ features if each feature is rarely active, by giving each feature its own direction and tolerating a little interference (Elhage et al., 2022). Then no neuron, and no direction found by PCA, lines up with a feature.

A sparse autoencoder (SAE) tries to undo this. It maps activations into a much wider layer under a penalty that keeps only a few units active, and reconstructs the input from them. If it works, each wide unit corresponds to one feature. Below, 12 sparse features are packed into 6 dimensions, and we check how many an SAE recovers.

```python
torch.manual_seed(0)
F, D = 12, 6
true_dirs = torch.nn.functional.normalize(torch.randn(D, F), dim=0)          # one direction per feature
feats = (torch.rand(20000, F) < 0.05).float() * torch.rand(20000, F)        # each feature active 5% of the time
acts = feats @ true_dirs.T                                                    # what we observe: 6 numbers
print("features per example:", round((feats > 0).sum(1).float().mean().item(), 2), "| dimensions:", D)

class SAE(torch.nn.Module):
    def __init__(self, d, width):
        super().__init__(); self.enc, self.dec = torch.nn.Linear(d, width), torch.nn.Linear(width, d)
    def forward(self, a):
        z = torch.relu(self.enc(a - self.dec.bias)); return self.dec(z), z

def train_sae(l1, steps=4000, width=24):
    torch.manual_seed(0); sae = SAE(D, width); opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
    for _ in range(steps):
        a = acts[torch.randint(0, len(acts), (512,))]
        rec, z = sae(a); loss = ((rec - a) ** 2).sum(1).mean() + l1 * z.abs().sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): sae.dec.weight.data = torch.nn.functional.normalize(sae.dec.weight.data, dim=0)
    return sae

def recovered(directions):
    best = (true_dirs.T @ torch.nn.functional.normalize(directions, dim=0)).abs().max(1).values
    return int((best > 0.9).sum())

_, _, Vt = torch.linalg.svd(acts - acts.mean(0), full_matrices=False)
print("PCA (6 directions): features matched with cosine > 0.9:", recovered(Vt.T))
for l1 in [0.003, 0.03, 0.06]:
    sae = train_sae(l1)
    with torch.no_grad():
        rec, z = sae(acts[:2000]); err = ((rec - acts[:2000]) ** 2).sum(1).mean().item()
        print(f"SAE, L1 {l1}: features recovered {recovered(sae.dec.weight)} of {F}, "
              f"active units per example {(z > 1e-3).sum(1).float().mean().item():.2f}, reconstruction error {err:.4f}")
```

PCA can only offer six directions for twelve features. The SAE, with enough sparsity pressure, finds most of the true directions; with too little it reconstructs perfectly but smears features across units. The trade-off between sparsity and reconstruction is the central tuning problem of real SAEs. Anthropic trained SAEs with millions of features on Claude 3 Sonnet (2024) and found features for concepts such as the Golden Gate Bridge or code vulnerabilities, which could be used to steer the model, and Google DeepMind released open SAEs for its Gemma models (Gemma Scope). Later work traces how features connect across layers into circuits (attribution graphs, 2025).

## Limits to keep in mind

- **Toy results are clean; real models are not.** In large models, circuits overlap, components do several jobs, and many features found by SAEs are hard to name.
- **Interpretations can be wrong.** Always confirm a story told by attention or probes with an intervention such as patching or ablation, and measure how much of the behaviour your circuit explains.
- **Coverage.** Finding some mechanisms is not the same as being able to rule out unwanted ones, which is what safety cases would need.

:::check
Which statements are right?

- ✓ In this model, patching the residual stream at the answer's value position after block 1 restores the clean answer.
- ✗ High attention from one position to another proves the model relies on that information.
  Attention shows possible flow; an intervention such as patching tests whether it matters.
- ✓ A linear probe that reads a property from a layer shows the property is linearly present there, not that the model uses it.
- ✗ A sparse autoencoder with a stronger L1 penalty always reconstructs the activations better.
  More sparsity usually costs reconstruction error; the two have to be balanced.
:::

:::recap What to keep
- Attention patterns suggest where information flows; the logit lens shows when the answer appears in the residual stream.
- Activation patching tests causally which activations carry the information; probes show what is linearly readable.
- Superposition packs more features than dimensions; sparse autoencoders find feature directions, trading sparsity against reconstruction.
- Confirm every interpretation with an intervention, and be modest about what toy results say about large models.
:::

## Exercises

1. Train a one-layer version of the model. Does it solve the task? Use attention patterns to explain why or why not.
2. Ablate (set to zero) the output of each layer-2 head in turn and measure accuracy. Is one head enough?
3. Make features in the superposition example active 20% of the time instead of 5%. How many can the SAE recover now, and why?

:::checked Sources and further reading
- N. Elhage et al., [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html), Anthropic, 2022
- C. Olsson et al., [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html), Anthropic, 2022
- nostalgebraist, [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens), 2020
- K. Meng et al., [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262), NeurIPS 2022 (causal tracing)
- S. Heimersheim and N. Nanda, [How to use and interpret activation patching](https://arxiv.org/abs/2404.15255), 2024
- G. Alain and Y. Bengio, [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644), 2016
- A. Templeton et al., [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html), Anthropic, 2024; T. Lieberum et al., [Gemma Scope](https://arxiv.org/abs/2408.05147), Google DeepMind, 2024
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), a library for this kind of work on open models
:::
