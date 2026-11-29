# AI Growth Dynamics

**Bonus point project for Adv Math for B&T - VUB**

**Website:** TBU when live

## Question

How fast is the computing power used to train AI models growing, and what does gradient descent (the method AI models learn with) look like as a dynamical system?

**Part 1: growth.** If training compute $C$ grows at a constant relative rate $r$, it follows the first-order ODE

$$\frac{dC}{dt} = rC \quad\Rightarrow\quad C(t) = C_0\,e^{rt} \quad\Rightarrow\quad \ln C(t) = \ln C_0 + rt$$

so on a log scale exponential growth is a straight line, and the doubling time is $\ln 2 / r$.

**Part 2: learning.** AI models learn by gradient descent: they repeatedly step "downhill" on their error (loss) function $L(\theta)$. In continuous time this is the system of ODEs

$$\frac{d\theta}{dt} = -\nabla L(\theta)$$

whose vector field, equilibria and eigenvalues decide where learning ends up, how fast it gets there, and when it blows up.

## Data

| File | Source | Coverage |
|------|--------|----------|
| `data/raw/notable_ai_models.csv` | [Epoch AI: Notable AI Models](https://epoch.ai/data/notable-ai-models) (CC BY 4.0) | 1,102 notable AI models, 1950–2026; 546 with a training-compute estimate |

Training compute is measured in FLOP (floating-point operations): the total number of arithmetic operations used to train a model. The committed CSV is a frozen copy, retrieved on 2026-11-29.

To re-download the data, run `python src/fetch_data.py`.

## Analyses

1. **How fast is AI compute growing?** Fit the exponential model to training compute by a straight-line fit of $\log C$ against time, before and after 2010, and convert the slopes into growth factors per year and doubling times.
2. **Gradient descent as a dynamical system.** Learn the trend line from analysis 1 by gradient descent. For this problem the gradient flow is a two-dimensional linear system, so its phase portrait, equilibrium and eigenvalues can be computed exactly. Use them to explain how fast learning converges, the largest learning rate before training diverges, and why rescaling the data speeds learning up.

## Main findings

*To be added after the analyses are complete.*

## Limitations

- **Estimates, not measurements.** Most training-compute figures are estimates by Epoch AI from published information (hardware, training time, model size), with stated confidence levels.
- **Selection.** The database covers "notable" models (state of the art, highly cited or historically important), not all AI models, and recent models are easier to document than old ones.
- **Missing values.** Only 546 of the 1,102 models have a compute estimate; companies increasingly do not disclose training details.
- **Simple learning problem.** Gradient descent on a straight-line fit has a single bowl-shaped loss. Real neural networks have far more parameters and non-convex losses with many saddle points, so analysis 2 shows the mechanics of learning, not the full complexity.

## Repository structure

```
data/raw/      source data (frozen copy)
src/           Python scripts
figures/       exported figures (PDF)
docs/          website source (GitHub Pages)
```

## Reproduce

```bash
pip install -r requirements.txt
python src/fetch_data.py   # optional: refresh the data
```
