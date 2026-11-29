---
title: Search and Planning Before Learning: BFS, Dijkstra, A*, Minimax with Alpha-Beta and Monte Carlo Tree Search
minutes: 70
group: 
lessons: l2301, a0201
---
:::goals What you will be able to do
- Frame a problem as search over states and actions, and pick BFS, Dijkstra or A* for it
- Write an admissible heuristic and show how much work A* saves without losing the best answer
- Play two-player games with minimax and alpha-beta pruning, then with Monte Carlo Tree Search, and connect MCTS to AlphaZero and to planning in LLM agents
:::

:::prereq Before you start
- **Needs**: {{NEEDS}}
- **Type**: Lesson (build). **Time**: about 70 minutes.
:::

:::plain The idea in one line
When you can simulate what each action does, you can plan by searching: try sequences of moves in your head, keep the promising ones, and use a cheap guess of the distance left to avoid exploring everything.
:::

## The problem

A warehouse robot must cross a floor to a pick station. Some aisles are wet and slow to cross. Later, the same team wants a bot that plays a board game well. Neither needs learning from data: the rules are known, so the agent can look ahead. Reinforcement learning, the subject of this phase, is what you reach for when you cannot look ahead cheaply or do not know the rules; search is what you use when you can, and the strongest game-playing systems combine the two.

## States, actions, costs

A search problem has a start state, actions that move between states, a cost per action, and a goal test. The grid below is the warehouse: `S` start, `G` goal, `#` shelving, `~` wet floor that costs 5 to cross instead of 1.

```python
import heapq
from collections import deque
GRID = """
S . . . . ~ ~ ~ ~ ~ . . . . G
. # # # # # # # # # # # # # .
. . . . . . . . . . . . . . .
. . . . # . . . . . . # . . .
. . . . # . . . . . . # . . .
. . . . # # # # # # # # . . .
. . . . . . . . . . . . . . .
""".strip().split("\n")
G = [row.split() for row in GRID]; H, W = len(G), len(G[0])
find = lambda ch: next((r, c) for r in range(H) for c in range(W) if G[r][c] == ch)
START, GOAL = find("S"), find("G")

def neighbours(p):
    r, c = p
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        q = (r + dr, c + dc)
        if 0 <= q[0] < H and 0 <= q[1] < W and G[q[0]][q[1]] != "#":
            yield q
step_cost = lambda q: 5 if G[q[0]][q[1]] == "~" else 1
def route(prev):
    p, out = GOAL, []
    while p: out.append(p); p = prev[p]
    return out[::-1]
```

## Breadth-first search: fewest steps

BFS explores states in order of how many steps away they are, using a queue. It finds the path with the fewest actions, which is the cheapest path only when every action costs the same.

```python
def bfs():
    prev, frontier, expanded = {START: None}, deque([START]), 0
    while frontier:
        p = frontier.popleft(); expanded += 1
        if p == GOAL: break
        for q in neighbours(p):
            if q not in prev: prev[q] = p; frontier.append(q)
    return prev, expanded

prev, n = bfs(); path = route(prev)
print(f"BFS:      {len(path) - 1} steps, cost {sum(step_cost(q) for q in path[1:])}, states expanded {n}")
```

BFS walks straight across the wet floor: fewest steps, but expensive.

## Dijkstra and A*: cheapest path

Dijkstra's algorithm replaces the queue with a priority queue ordered by the cost so far, $g(n)$, so it finds the cheapest path. A* orders by $f(n) = g(n) + h(n)$, where the heuristic $h(n)$ estimates the cost still to go. If $h$ never overestimates (it is admissible), A* still returns the cheapest path, and it expands far fewer states because it heads towards the goal. With $h = 0$, A* is Dijkstra.

On a grid where each move costs at least 1, the Manhattan distance to the goal is admissible: you cannot get there in fewer moves.

```python
def a_star(h):
    g, prev, frontier, done, expanded = {START: 0}, {START: None}, [(h(START), 0, START)], set(), 0
    while frontier:
        f, cost, p = heapq.heappop(frontier)
        if p in done: continue
        done.add(p); expanded += 1
        if p == GOAL: break
        for q in neighbours(p):
            new = cost + step_cost(q)
            if new < g.get(q, float("inf")):
                g[q] = new; prev[q] = p; heapq.heappush(frontier, (new + h(q), new, q))
    return prev, expanded, g[GOAL]

manhattan = lambda p: abs(p[0] - GOAL[0]) + abs(p[1] - GOAL[1])
for name, h in [("Dijkstra", lambda p: 0), ("A*", manhattan)]:
    prev, n, cost = a_star(h); path = route(prev)
    print(f"{name:9} {len(path) - 1} steps, cost {cost}, states expanded {n}")
```

Both take the dry detour with cost 18; A* explores a fraction of the floor to find it. A heuristic that overestimates (try `2 * manhattan`) explores even less but can return a worse path. Route planners, game pathfinding and robot motion planning use A* and its variants every day; in road networks, preprocessing such as contraction hierarchies makes queries over millions of junctions take milliseconds.

## Two players: minimax and alpha-beta

In a game, the other side moves too. Minimax assumes the opponent plays their best: your value for a position is the maximum over your moves of the minimum over their replies, recursively, down to the end of the game. Alpha-beta pruning skips branches that cannot change the decision: once you know a move lets the opponent force a result worse than an option you already have, you stop examining it.

```python
LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
def winner(b):
    for a, c, d in LINES:
        if b[a] != "." and b[a] == b[c] == b[d]: return b[a]
    return "draw" if "." not in b else None
moves = lambda b: [i for i, x in enumerate(b) if x == "."]
play = lambda b, i, p: b[:i] + p + b[i + 1:]
other = lambda p: "O" if p == "X" else "X"

visited = 0
def minimax(b, p, me, alpha=-2, beta=2, prune=True):
    global visited; visited += 1
    w = winner(b)
    if w: return 0 if w == "draw" else (1 if w == me else -1)
    best = -2 if p == me else 2
    for i in moves(b):
        v = minimax(play(b, i, p), other(p), me, alpha, beta, prune)
        if p == me: best = max(best, v); alpha = max(alpha, v)
        else: best = min(best, v); beta = min(beta, v)
        if prune and alpha >= beta: break                  # the opponent will never allow this line
    return best

for prune in (False, True):
    visited = 0; value = minimax("." * 9, "X", "X", prune=prune)
    print(f"alpha-beta {'on ' if prune else 'off'}: value {value} (0 = draw with perfect play), positions visited {visited:,}")
```

Tic-tac-toe has a small tree. Chess has about ${10}^{120}$ possible games, so programs search a few moves deep and score the leaves with an evaluation function, exactly like A*'s heuristic; Deep Blue (1997) did this with alpha-beta at 200 million positions a second.

## Monte Carlo Tree Search

Go defeated minimax: too many moves per turn and no good hand-written evaluation function. Monte Carlo Tree Search (MCTS) needs neither. It grows a tree from the current position by repeating four steps:

1. **Select**: walk down the tree choosing children by the UCT rule, average result plus an exploration bonus, $\bar w_i + c\sqrt{\ln N / n_i}$.
2. **Expand**: add one untried move.
3. **Simulate**: play random moves to the end of the game.
4. **Back up**: record the result on every node visited.

After enough iterations, play the most-visited move. The exploration bonus is the same idea as the upper confidence bound for bandits: try options you are unsure about, but keep returning to the ones that work.

```python
import math, random
def mcts(board, player, iters=400, c=1.4, rng=random.Random(0)):
    N, Wins, children = {}, {}, {}
    def rollout(s, q):
        while winner(s) is None: s = play(s, rng.choice(moves(s)), q); q = other(q)
        return winner(s)
    for _ in range(iters):
        s, q, path = board, player, []
        while winner(s) is None and s in children and all((s, m) in N for m in children[s]):   # select
            total = sum(N[(s, m)] for m in children[s])
            m = max(children[s], key=lambda m: Wins[(s, m)] / N[(s, m)] + c * math.sqrt(math.log(total) / N[(s, m)]))
            path.append((s, m, q)); s = play(s, m, q); q = other(q)
        if winner(s) is None:                                                                 # expand
            children.setdefault(s, moves(s))
            m = rng.choice([m for m in children[s] if (s, m) not in N])
            path.append((s, m, q)); N[(s, m)] = Wins[(s, m)] = 0; s = play(s, m, q); q = other(q)
        result = rollout(s, q)                                                                # simulate
        for s0, m, q0 in path:                                                                # back up
            N[(s0, m)] += 1; Wins[(s0, m)] += 1 if result == q0 else 0.5 if result == "draw" else 0
    return max(children[board], key=lambda m: N[(board, m)])

def game(x_policy, o_policy, rng):
    b, p = "." * 9, "X"
    while winner(b) is None:
        b = play(b, (x_policy if p == "X" else o_policy)(b, p, rng), p); p = other(p)
    return winner(b)

from collections import Counter
random_player = lambda b, p, rng: rng.choice(moves(b))
mcts_player = lambda b, p, rng: mcts(b, p, 400, rng=rng)
perfect = lambda b, p, rng: max(moves(b), key=lambda i: minimax(play(b, i, p), other(p), p))
rng = random.Random(1)
print("MCTS (X) vs random :", dict(Counter(game(mcts_player, random_player, rng) for _ in range(40))))
print("MCTS (X) vs perfect:", dict(Counter(game(mcts_player, perfect, rng) for _ in range(10))))
print("O to move on XX.OO....: MCTS plays square", mcts("XX.OO....", "O", 400, rng=random.Random(3)), "(5 wins at once)")
```

With 400 random playouts per move and no knowledge of strategy, MCTS never loses to a random player and draws against perfect play.

## From MCTS to AlphaZero, and to LLM agents

AlphaGo (2016) and AlphaZero (2017) kept MCTS but replaced its two weak parts with learned networks: a policy network to choose which moves to try, and a value network to score positions instead of random playouts. The networks were trained by reinforcement learning from self-play, which this phase covers next. Search made the learned networks stronger; the networks made search affordable.

The same pattern now appears in agents built on language models. Tree of Thoughts (2023) lets a model propose several next reasoning steps, score them, and search over them with BFS or DFS; LATS (2023) runs MCTS over an agent's actions, using the model to propose actions and to judge outcomes. When an agent can try an action, see the result and back up, planning by search often beats a single long chain of reasoning, at the cost of more model calls.

:::check
Which statements are right?

- ✓ BFS returns the path with the fewest actions, which is the cheapest only when all actions cost the same.
- ✗ Any heuristic makes A* faster without changing the answer.
  Only an admissible heuristic (one that never overestimates) guarantees the cheapest path.
- ✓ Alpha-beta pruning returns the same value as plain minimax while visiting fewer positions.
- ✗ MCTS needs a hand-written evaluation function for positions.
  It estimates positions from random playouts; AlphaZero replaced those with a learned value network.
:::

:::recap What to keep
- Search needs a model of what actions do; if you have one, plan before you learn.
- BFS for fewest steps, Dijkstra for cheapest, A* with an admissible heuristic for cheapest with far less work.
- Minimax with alpha-beta for perfect-information games you can search deeply; MCTS when branching is huge and evaluation is hard.
- AlphaZero = MCTS + learned policy and value; LLM agents increasingly search over thoughts and actions the same way.
:::

## Exercises

1. Make wet floor cost 2 instead of 5. Which route do Dijkstra and A* take now, and why?
2. Give the robot diagonal moves costing 1.4. Is Manhattan distance still admissible? Write one that is.
3. Pit two MCTS players against each other with 50 and 800 iterations. How does the result change as the weaker player gets more iterations?

:::checked Sources and further reading
- P. Hart, N. Nilsson and B. Raphael, [A Formal Basis for the Heuristic Determination of Minimum Cost Paths](https://doi.org/10.1109/TSSC.1968.300136), 1968 (A*)
- S. Russell and P. Norvig, [Artificial Intelligence: A Modern Approach](https://aima.cs.berkeley.edu/), 4th edition, chapters 3 to 6
- L. Kocsis and C. Szepesvári, [Bandit Based Monte-Carlo Planning](https://doi.org/10.1007/11871842_29), ECML 2006 (UCT)
- D. Silver et al., [Mastering the game of Go with deep neural networks and tree search](https://doi.org/10.1038/nature16961), Nature, 2016; [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://doi.org/10.1126/science.aar6404), Science, 2018
- S. Yao et al., [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601), NeurIPS 2023
- A. Zhou et al., [Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models](https://arxiv.org/abs/2310.04406), ICML 2024
:::
