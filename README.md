# BRACKET-MoE

**Can a router predict which of two experts should run first?**

Research proposal by mitsake · 22 December 2026

A residual expert changes the input seen by the next expert. A useful first step can even increase the loss. BRACKET-MoE proposes to score **which experts work well together** and **which should go first** separately, before executing either expert.

**Status.** This repository contains a proposed router and a reproducible synthetic experiment. The experiment uses known targets and expert internals. Training a target-free router and measuring its cost on language models remain open tasks.

## Proposed router

Given a hidden state $h$, a lightweight network predicts a score $s_i$ and two vectors $p_i,q_i\in\mathbb R^r$ for each expert. For distinct experts, score the path $i\to j$ by

$$
S_{i\to j}=s_i+s_j+C_{ij}+B_{ij},
\qquad C_{ij}=C_{ji},
\qquad B_{ij}=p_i^\top q_j-p_j^\top q_i.
$$

Higher scores indicate greater predicted utility. The symmetric term $C$ captures compatibility. Reversing the path changes the score by $2B_{ij}$. This allows cyclic preferences such as $A$ before $B$, $B$ before $C$, and $C$ before $A$.

A first implementation can set $C=0$ to isolate the ordering effect. For training, evaluate both orders on sampled pairs with a frozen backbone. With utility defined as negative task loss, supervise $B_{ij}$ with $(L_{j\to i}-L_{i\to j})/2$ and the symmetric score with the mean utility. At inference the router should see only $h$.

The factors for $B$ require $2Nr$ values for $N$ experts. Scoring every pair still costs $O(N^2r)$. A practical speedup also requires candidate selection and latency measurements.

## Why a Lie bracket?

Let $F_i(h)=h+\epsilon E_i(h)$ and $J_i=DE_i(h)$. For smooth experts, Taylor expansion gives

$$
F_j(F_i(h))-F_i(F_j(h))
=\epsilon^2\big(J_jE_i-J_iE_j\big)+O(\epsilon^3).
$$

The leading vector is the Lie bracket under the convention used here. Its magnitude measures sensitivity to order. To decide which order helps, we also need a direction of improvement.

For a smooth downstream loss, let $g=\nabla_h L(h)$, $v_i=E_i(h)$ and $u_i=J_i^\top g$. Stack the vectors as rows of $V,U\in\mathbb R^{N\times d}$. Then

$$
M_{ij}=g^\top J_jE_i,\qquad M=VU^\top,
$$

$$
L_{i\to j}-L_{j\to i}
=\epsilon^2(M-M^\top)_{ij}+O(\epsilon^3).
$$

The learned **utility** preference therefore targets the negative half of this loss difference. The rank bound $\mathrm{rank}(M-M^\top)\leq\min(N,2d)$ follows directly from the factorization. It gives no useful compression guarantee when $d\geq N$. Whether a much smaller learned rank $r$ preserves useful ordering information is an empirical question.

## Synthetic experiment

The test uses 16 random residual experts in eight dimensions, a linear readout and a nonlinear scalar target.

$$
E_i(x)=b_i\tanh(a_i^\top x),\qquad
L(h;x)=(A^\top h-\tanh(B^\top x))^2.
$$

All vectors use pseudorandom coordinates in $[-1,1)$ with seed 8671. Each scale uses the same experts and inputs. Paths contain exactly two distinct experts, giving 240 ordered paths.

The approximation evaluates the loss at the predicted state

$$
\hat h_{i\to j}=x+\epsilon(E_i+E_j)+\epsilon^2J_jE_i.
$$

This uses the full directed correction. It does not train or evaluate the proposed low-rank router.

### Can the approximation choose the better order?

| Scale | Best path starts by increasing loss | Correct order comparisons | Accuracy |
|---:|---:|---:|---:|
| 0.1 | 49 / 2,000 | 59,835 / 60,000 | 99.73% |
| 0.5 | 303 / 2,000 | 59,051 / 60,000 | 98.42% |
| 1.0 | 581 / 2,000 | 57,635 / 60,000 | 96.06% |
| 2.0 | 870 / 2,000 | 54,166 / 60,000 | 90.28% |

Order accuracy compares all 120 unordered pairs on the first 500 inputs. Comparisons sharing inputs and experts are correlated. The first column uses the best two-step path even if stopping early would be better.

### Can it find the best pair?

Mean squared error over 2,000 inputs per scale. Lower is better.

| Scale | Greedy | Additive | Taylor | Taylor + rerank 4 | Exhaustive |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.88878 | 0.88926 | 0.88569 | 0.88569 | 0.88569 |
| 0.5 | 0.21053 | 0.24096 | 0.18620 | 0.18451 | 0.18450 |
| 1.0 | 0.02666 | 0.17583 | 0.04118 | 0.00888 | 0.00761 |
| 2.0 | 0.01307 | 1.04507 | 0.18288 | 0.00363 | 0.00028 |

- **Greedy** minimizes the true loss at each step.
- **Additive** drops the interaction term. Both orders tie, so the lower expert index runs first.
- **Taylor** selects the path with the lowest approximate loss.
- **Taylor + rerank 4** selects by true loss among the four highest-ranked candidates.
- **Exhaustive** minimizes true loss over all 240 paths.

At scale 2, Taylor gets 90.28% of pairwise decisions right yet produces higher error than greedy search. Choosing the order of a given pair and finding a good pair are different problems. Reranking helps here, but requires target information. The script evaluates every path for comparison and provides no runtime benchmark.

<details>
<summary>Reproduce both tables with Node.js (no dependencies)</summary>

Save the following block as **experiment.js** and run **node experiment.js**. The output gives the two counts followed by the five mean errors in table order.

```js
const vec = () => Array.from({length: 8}, random)
let seed
function random() {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
  return seed / 2**31 - 1
}
const dot = (a,b) => a.reduce((s,x,i) => s + x*b[i], 0)
const ids = Array.from({length:16}, (_,i) => i)
const minBy = (xs,f) => xs.reduce((a,b) => f(a) <= f(b) ? a : b)

for (const t of [0.1, 0.5, 1, 2]) {
  seed = 8671
  const A = vec(), B = vec()
  const E = ids.map(() => [vec(), vec()])
  let worse = 0, correct = 0
  const mse = [0,0,0,0,0]
  for (let k=0; k<2000; k++) {
    const x = vec(), y = Math.tanh(dot(B,x)), z = dot(A,x)
    const loss = p => (p-y)**2
    const f = E.map(([a]) => Math.tanh(dot(a,x)))
    const w = E.map(([,b]) => dot(A,b))
    const d = ids.map(i => t*w[i]*f[i])
    const first = minBy(ids, i => loss(z+d[i]))
    const paths = []
    for (const i of ids) {
      const h = x.map((v,l) => v+t*f[i]*E[i][1][l])
      for (const j of ids) {
        if (i === j) continue
        const p = z+(d[i]+d[j])
        const cross = t*t*w[j]*(1-f[j]**2)*dot(E[j][0],E[i][1])*f[i]
        const out = dot(A,h)+t*w[j]*Math.tanh(dot(E[j][0],h))
        paths.push({i, exact:loss(out), add:loss(p), approx:loss(p+cross)})
      }
    }
    if (k<500) for (const i of ids) for (const j of ids) if (i<j) {
      const a = paths[15*i+j-1], b = paths[15*j+i]
      correct += Number((a.exact<b.exact) === (a.approx<b.approx))
    }
    const best = ps => minBy(ps, p => p.exact)
    const oracle = best(paths)
    worse += Number(loss(z+d[oracle.i]) > loss(z))
    const ranked = paths.slice().sort((a,b) => a.approx-b.approx)
    const picks = [best(paths.filter(p => p.i===first)), minBy(paths,p=>p.add),
                   ranked[0], best(ranked.slice(0,4)), oracle]
    picks.forEach((p,i) => mse[i] += p.exact/2000)
  }
  console.log({t, worse, correct, mse})
}
```

</details>

## What would make this useful?

- [ ] Measure the singular spectra of exact order-dependent loss differences on trained models across seeds and layers.
- [ ] Compare a scalar ordering, an unconstrained pair scorer and the antisymmetric router at matched budgets. Include a random-order baseline and a symmetric-only ablation.
- [ ] Evaluate held-out task loss, regret relative to the best path, and the frequency of cyclic preferences. Report results separately for near-ties.
- [ ] Measure end-to-end latency, memory and expert load against parallel and sequential routing. Reject the efficiency hypothesis if routing overhead consumes the savings.

## Related work

| Work | Connection |
|---|---|
| [Modeling Intransitivity in Matchup and Comparison Data](https://www.cs.cornell.edu/people/tj/publications/chen_joachims_16a.pdf) | The Blade–Chest inner-product model already contains the antisymmetric scoring form used here. |
| [Chain-of-Experts](https://arxiv.org/abs/2506.18945) | Iterative expert routing and communication within a layer. |
| [Mixture of Raytraced Experts](https://arxiv.org/abs/2507.12419) | Dynamic expert sequences with variable depth and width. |
| [Dynamic Reasoning Chains](https://arxiv.org/abs/2509.20577) | Adaptive computation through depth-specialized experts. |
| [Path-Constrained Mixture-of-Experts](https://arxiv.org/abs/2603.18297) | Limits the space of expert paths through router sharing. |
| [Redundancy Meets Synergy](https://arxiv.org/abs/2610.00558) | Dependency-aware selection of compact expert subsets. |
| [HOPE](https://huggingface.co/blog/amazon/higher-order-pruning-experts) | Higher-order expert interactions for pruning. |
| [Pretraining Builds Cooperation, Not Components](https://aclanthology.org/2026.findings-aacl.149/) | Lie brackets as a diagnostic for coordination between Transformer layers. |

The question here is whether an input-conditioned, antisymmetric score can predict the better execution order before either expert runs. Priority and practical benefit remain open.

