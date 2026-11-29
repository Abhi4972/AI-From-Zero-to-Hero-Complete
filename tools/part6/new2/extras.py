"""Interview questions and step-through diagrams for the seven lessons in new2/ (written for this course, Nov 2026).
Keys are the source file stems; place_new2.py maps them to lesson ids."""

QA = {
"01-explaining-predictions": [
 ("explain", 2, 5, "A random forest's feature importance chart ranks a customer ID column third. What is going on, and what would you show instead?",
  """**Short answer.** The built-in chart is mean decrease in impurity, computed on the training data. A column with many distinct values offers many split points, so a deep forest uses it to fit noise, and it earns importance without helping on new data. Show permutation importance on a held-out set: shuffle the column, measure the drop in the metric you care about, repeat a few times for a spread.

**What to add.** If the ID still matters on held-out data, suspect leakage (IDs assigned in an order that tracks the target, or duplicates across train and test). If two features are correlated, permute them together, because shuffling one alone leaves the other carrying the signal."""),
 ("tradeoff", 3, 8, "You must give each declined applicant their top three reasons. Compare permutation importance, partial dependence and SHAP for this, and say what you would ship.",
  """**Short answer.** Only a local method works: permutation importance and partial dependence are global, they describe the model over everyone. Use Shapley values per decision (TreeSHAP for tree models), take the features that pushed this applicant's risk up most, and map each to approved wording.

**Details that interviewers look for.**
- State the background data used for "feature unknown" and keep it fixed, so reasons are reproducible.
- Block features that must never appear as reasons (protected characteristics, IDs); if one shows up, fix the model.
- Log the values with each decision for audit, and test stability: small changes in input should not reorder reasons wildly.
- Explanations describe the model, not causes; the notice should not promise that changing a feature will change the outcome unless that is also true of the model."""),
 ("code", 2, 15, "Without libraries, compute exact Shapley values for one prediction of a model with five features, and check them.",
  """**Short answer.** Enumerate all subsets of the other features for each feature, weight each marginal contribution by |S|!(n-|S|-1)!/n!, and define the value of a subset as the model's mean prediction over a background sample with the subset's features fixed to the instance's values. Cache subset values (2^n of them).

**The check.** Efficiency: the values must sum to the prediction for the instance minus the mean prediction over the background. Also check symmetry (two identical columns get equal values) and the dummy property (a feature the model ignores gets zero)."""),
],
"02-recsys-cf": [
 ("explain", 2, 5, "Explain matrix factorization for recommendations to a product manager, then to an engineer.",
  """**Product manager.** We give every customer and every book a short list of hidden "taste" numbers learned from ratings. Books and people whose numbers line up are good matches. Nobody names the numbers; they come from the patterns in who liked what.

**Engineer.** Predict a rating as global mean + user bias + item bias + the dot product of a user vector and an item vector of size k. Fit by minimising squared error on observed ratings plus an L2 penalty on biases and vectors, with SGD or alternating least squares. Regularisation and k are tuned on held-out ratings; with implicit feedback, use a confidence-weighted variant over all user-item pairs."""),
 ("debug", 3, 8, "Your new recommender beats the old one on offline RMSE, but click-through falls in the A/B test. Give likely causes.",
  """**Likely causes.**
- RMSE on observed ratings measures accuracy on items people chose to rate, not ranking quality for items they have not seen; evaluate ranking metrics (recall@K, NDCG@K) on a time-based split.
- The model may predict mid-range ratings well while ranking the top worse; RMSE rewards being close, ranking rewards order.
- Popularity and exposure bias: the training data reflects what the old system showed.
- Leakage in the offline split (random rather than by time) flattered the new model.
- Serving differences: features or candidate sets differ online (training-serving skew)."""),
 ("estimate", 2, 5, "A shop has 10 million users and 2 million items. How much memory do 64-dimensional float32 embeddings for both take, and what does that imply for serving?",
  """**Arithmetic.** (10M + 2M) x 64 x 4 bytes = 3.07 GB. Item vectors alone are 2M x 64 x 4 = 512 MB, which fits in memory on one server and in an ANN index; user vectors are usually computed or looked up per request rather than all held in the index.

**Implication.** Retrieval over 2M items by brute force is 2M dot products of 64 numbers (about 256M multiply-adds) per request, too slow at high traffic, so you use an approximate nearest-neighbour index and accept a small recall loss."""),
],
"03-recsys-two-tower": [
 ("explain", 3, 6, "Why does a two-tower model trained with in-batch negatives under-recommend popular items, and how do you fix it?",
  """**Short answer.** Each example's negatives are the other positives in the batch, so an item appears as a negative in proportion to its popularity. The softmax then learns roughly "how much more than its popularity does this user like this item", pushing popular items down. The logQ correction subtracts the log of each item's sampling probability from its logit during training (Yi et al., 2019), so the loss behaves as if negatives were sampled uniformly.

**Also mention.** Mixing in uniformly sampled negatives, and evaluating with the popularity baseline beside the model."""),
 ("defend", 3, 10, "Design the recommendation pipeline for a store with 5 million products and a 100 ms page budget.",
  """**Shape.** Several retrieval sources in parallel (two-tower ANN over item vectors, co-purchase item-to-item, recent popularity), merged to a few hundred candidates in about 20 ms. A ranker (gradient-boosted trees or a small deep network) with user, item and cross features, predicting purchase probability, in about 30 ms. Re-ranking for business rules, de-duplication and diversity (MMR), then the page.

**Around it.** Precompute item vectors offline, refresh the index daily and new items hourly with feature-based vectors; compute the user vector per request from recent history. Log impressions as well as clicks to train the ranker without exposure bias; reserve some traffic for exploration; launch through an A/B test on revenue with guardrails."""),
 ("code", 2, 10, "Implement recall@K and NDCG@K for a leave-last-out evaluation.",
  """**Short answer.** For each user, score all items, mask the ones already in their training history, take the top K, and look for the held-out item.

```
recall = 1 if target in topK else 0
ndcg = 1 / log2(rank + 1) if target in topK else 0   # rank starts at 1
```

Average over users. With one relevant item per user, ideal DCG is 1, so NDCG needs no normalisation. Mention the trap: computing metrics on a sample of negative items instead of all items can change model rankings (Krichene and Rendle, 2020)."""),
],
"04-gnn": [
 ("explain", 2, 5, "What is message passing in a graph neural network, and why must the aggregation ignore order?",
  """**Short answer.** Each layer, every node collects messages from its neighbours (their current vectors through a learned map), combines them with an aggregation, and updates its own vector from that aggregate and its previous vector. The weights are shared across nodes.

**Order.** A node's neighbours have no natural order and their number varies, so the aggregation must be a symmetric function such as sum, mean or max. That makes the output the same however the graph's nodes are numbered (permutation invariance), which is what makes the model valid for graphs at all."""),
 ("debug", 3, 7, "Adding more GCN layers made node classification worse. Why, and what would you try?",
  """**Cause.** Over-smoothing: each GCN layer averages a node with its neighbours, and repeated averaging drives all node vectors in a connected component towards the same value, so classes blur. Deeper models are also harder to train.

**Try.** Two to four layers; residual or skip connections; jumping knowledge (combine every layer's output); attention over neighbours (GAT) so a node can ignore some; normalisation such as PairNorm; or precomputing multi-hop features once and using a shallow model."""),
 ("tradeoff", 3, 8, "For fraud detection on a payments graph that gains millions of new accounts a day, GCN or GraphSAGE? Defend it.",
  """**Answer.** GraphSAGE-style inductive models. They learn a function of a node's features and sampled neighbourhood, so new accounts get representations without retraining, and neighbour sampling bounds the cost for hubs (merchants with millions of payers). A transductive GCN computed over a fixed full graph would need retraining or full-graph recomputation as the graph changes.

**Production notes.** Use time-respecting neighbourhoods (only edges that existed before the event) to avoid leakage; precompute embeddings in batch and refresh frequently; combine graph features with a tabular model; watch for adversaries who add camouflage edges."""),
],
"05-classical-search": [
 ("explain", 2, 5, "Why does A* return the cheapest path with an admissible heuristic, and what happens with an inadmissible one?",
  """**Short answer.** A* expands nodes in order of f = g + h. If h never overestimates the remaining cost, then when the goal is popped from the priority queue, every unexpanded node has f at least as large, so no cheaper path can exist through them. With an inadmissible heuristic, A* may pop the goal through a more expensive path before exploring the true cheapest one; it is often faster but not guaranteed optimal (weighted A* trades optimality for speed on purpose).

**Bonus.** If h is also consistent, each node is expanded at most once."""),
 ("tradeoff", 3, 8, "When would you plan with search instead of learning a policy with reinforcement learning?",
  """**Search** when you have a fast, accurate model of the environment (rules, a simulator, a map) and enough time per decision: route planning, puzzles, scheduling, board games. It needs no training data and adapts instantly to new goals.

**RL** when you cannot simulate cheaply, the model is unknown, or decisions must be instant. The two combine: AlphaZero learns policy and value networks and uses them to guide MCTS; LLM agents search over candidate actions when they can try and observe results."""),
 ("code", 2, 12, "Implement UCT selection for MCTS and explain each term.",
  """**Formula.** For each child i of a node visited N times, pick the one maximising w_i / n_i + c * sqrt(ln N / n_i).

- w_i / n_i is the average result from that move (exploitation).
- sqrt(ln N / n_i) is large for rarely tried moves and shrinks as they are tried (exploration).
- c balances the two; sqrt(2) is the textbook value, tuned in practice.

**Details.** Try every unvisited child before applying the formula (division by zero); record results from the perspective of the player who moved; play the most visited move at the end, not the highest average, because visit counts are more robust."""),
],
"06-interpretability-hands-on": [
 ("explain", 3, 6, "What is activation patching, and why is it stronger evidence than attention patterns or probes?",
  """**Short answer.** Run the model on a clean input and a corrupted input that changes the answer, then copy one internal activation (a layer, a position, a head) from the clean run into the corrupted run and measure how much of the clean answer returns. Activations whose restoration restores the behaviour are causally involved.

**Why stronger.** Attention shows where information could flow; probes show what is readable. Neither shows the model uses it. Patching intervenes on the computation, so it tests use. Caveats: the result depends on the corruption chosen, and patching single components can miss behaviour spread across many."""),
 ("explain", 3, 6, "What is superposition, and why do sparse autoencoders help?",
  """**Superposition.** A layer with d dimensions can represent many more than d features if each feature is rarely active, by assigning features nearly orthogonal directions and tolerating interference. Then individual neurons respond to several unrelated features (polysemantic), and neither neurons nor PCA directions line up with features.

**SAEs.** Train an autoencoder with many more hidden units than d and a sparsity penalty, on the model's activations. Sparsity pushes each input to be explained by a few units, so units align with the underlying feature directions. The cost is a trade-off between reconstruction error and sparsity, plus dead or uninterpretable units."""),
 ("defend", 4, 10, "A team claims it has found the circuit that makes a model refuse harmful requests. What evidence would convince you?",
  """**Ask for.**
- A causal test: ablating or patching the circuit's components changes refusal behaviour on held-out prompts, by a stated amount.
- Faithfulness: how much of the model's behaviour the circuit alone reproduces (for example, the effect with everything else ablated).
- Specificity: the intervention does not break unrelated abilities.
- Robustness: the result holds across paraphrases, languages and corruption choices, and against prompts designed to bypass refusal.
- Replication on another checkpoint or model size.

**Be cautious about.** Stories built only from attention maps, probes or a few hand-picked examples."""),
],
"07-gpu-kernels": [
 ("estimate", 2, 6, "Roughly how many tokens per second can one sequence decode on a 7-billion-parameter BF16 model on one H100, and what limits it?",
  """**Arithmetic.** Each decode step reads all the weights: 7e9 x 2 bytes = 14 GB. At 3.35 TB/s that takes about 4.2 ms, so at most about 240 tokens per second for one sequence, before KV-cache reads and overheads; real numbers are lower.

**Limit.** Memory bandwidth, not compute: each weight does about two FLOPs per step. Batching many sequences shares each weight read, so total throughput rises nearly linearly until the matmuls become compute-bound; quantising weights to 8 or 4 bits cuts the bytes per step."""),
 ("explain", 3, 7, "How does FlashAttention speed up attention without changing the result?",
  """**Short answer.** Standard attention writes the N x N score and probability matrices to HBM and reads them back. FlashAttention processes queries, keys and values in tiles that fit in on-chip SRAM, and computes the softmax incrementally with a running maximum and running sum (the online softmax), rescaling partial results when the maximum changes. The full matrix never touches HBM, so memory traffic falls sharply and memory use becomes linear in sequence length. The arithmetic is exact, not an approximation. The backward pass recomputes scores from tiles instead of storing them."""),
 ("debug", 3, 8, "You wrote a Triton kernel for a fused activation. It is correct but only reaches 25% of HBM bandwidth. What do you check?",
  """**Check.**
- Is the work big enough? Small tensors are dominated by launch overhead; measure at production sizes.
- Block size and grid: too few programs leave SMs idle; try several BLOCK values or use autotuning.
- Memory access: loads should be contiguous and aligned; strided or transposed access wastes bandwidth.
- Extra traffic: hidden reads (loading a mask or bias tensor per element), or writing intermediates.
- Data type conversions done in a separate pass.
- Measure with Nsight Compute: achieved bandwidth, occupancy and stall reasons tell you which of these it is."""),
],
}

DIAGRAMS = {
"01-explaining-predictions": [
 ("Shapley values: one prediction, shared fairly", """flowchart LR
  B["Average score<br/>over everyone"] --> D1["+ income"]
  D1 --> D2["+ late payments"]
  D2 --> D3["+ debt ratio"]
  D3 --> D4["+ branch, age<br/>(about zero)"]
  D4 --> P["This applicant's<br/>score"]
  P --> R["Top positive contributions<br/>become reason codes"]"""),
 ("Permutation importance", """flowchart TD
  M["Trained model"] --> S["Score on held-out data"]
  M --> SH["Shuffle one column"]
  SH --> S2["Score again"]
  S --> DROP["Drop = importance"]
  S2 --> DROP
  DROP --> REP["Repeat per column,<br/>several shuffles each"]"""),
],
"02-recsys-cf": [
 ("Step 3: matrix factorization", """flowchart LR
  R["Ratings matrix<br/>600 x 300, 86% empty"] --> F["Factorise"]
  F --> PU["User vectors p_u<br/>(8 numbers each)"]
  F --> QI["Item vectors q_i<br/>(8 numbers each)"]
  PU --> DOT["mu + b_u + b_i + p_u . q_i"]
  QI --> DOT
  DOT --> PRED["Predicted rating<br/>for every empty cell"]"""),
],
"03-recsys-two-tower": [
 ("Three stages", """flowchart LR
  ALL["All items<br/>(millions)"] --> RET["Retrieval<br/>two-tower + ANN index"]
  RET --> C["A few hundred<br/>candidates"]
  C --> RANK["Ranking<br/>rich features"]
  RANK --> RR["Re-ranking<br/>rules, diversity"]
  RR --> PAGE["The page"]"""),
 ("A two-tower model", """flowchart TD
  H["User's history<br/>(items opened)"] --> UT["User tower:<br/>mean embedding + MLP"]
  I["Candidate item"] --> IT["Item tower:<br/>embedding"]
  UT --> DOT["Dot product of<br/>normalised vectors"]
  IT --> DOT
  DOT --> SM["Softmax over the batch,<br/>minus log popularity"]"""),
],
"04-gnn": [
 ("Message passing", """flowchart LR
  N1["Neighbour 1"] --> MSG["Messages<br/>(shared weights)"]
  N2["Neighbour 2"] --> MSG
  N3["Neighbour 3"] --> MSG
  MSG --> AGG["Aggregate<br/>sum, mean or max"]
  SELF["Node's own vector"] --> UPD["Update<br/>combine + non-linearity"]
  AGG --> UPD
  UPD --> NEW["Node's new vector"]"""),
],
"05-classical-search": [
 ("Dijkstra and A*: cheapest path", """flowchart LR
  BFS["BFS<br/>queue by steps"] --> B1["Fewest steps:<br/>cost 34 through water"]
  DJ["Dijkstra<br/>order by g"] --> D1["Cheapest: cost 18,<br/>67 states expanded"]
  AS["A*<br/>order by g + h"] --> A1["Cheapest: cost 18,<br/>24 states expanded"]"""),
 ("Monte Carlo Tree Search", """flowchart LR
  S["Select<br/>UCT down the tree"] --> E["Expand<br/>one new move"]
  E --> SIM["Simulate<br/>random play to the end"]
  SIM --> BK["Back up<br/>result to every node visited"]
  BK --> S"""),
],
"06-interpretability-hands-on": [
 ("Tool 1: attention patterns", """flowchart LR
  K["key token"] --> V["value token<br/>(layer 1 head looks back<br/>at its own key)"]
  V --> L["last position<br/>(layer 2 heads attend to the<br/>value of the asked key)"]
  L --> OUT["answer"]"""),
 ("Tool 3: activation patching", """flowchart TD
  CL["Clean prompt"] --> CA["Clean activations"]
  CO["Corrupted prompt<br/>(answer changed)"] --> RUN["Corrupted run"]
  CA -->|"copy one layer + position"| RUN
  RUN --> M["Does the clean<br/>answer come back?"]
  M --> LOC["Yes: that activation<br/>carries the information"]"""),
],
"07-gpu-kernels": [
 ("What a kernel is", """flowchart TD
  HBM["HBM 80 GB<br/>3.35 TB/s"] --> L2["L2 cache 50 MB"]
  L2 --> SMEM["Shared memory<br/>up to 228 KB per SM"]
  SMEM --> REG["Registers"]
  REG --> TC["Tensor cores<br/>~989 TFLOP/s BF16"]"""),
 ("FlashAttention: tiling plus the online softmax", """flowchart LR
  T1["Load a tile of K, V<br/>into SRAM"] --> SC["Scores for the tile"]
  SC --> UPD["Update running max,<br/>running sum, output"]
  UPD --> NEXT{"More tiles?"}
  NEXT -->|yes| T1
  NEXT -->|no| OUT["Divide by the sum:<br/>exact attention output"]"""),
],
}
