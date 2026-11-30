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

### 1. How fast is AI compute growing? - `src/analysis_growth.py`

- Use the 546 models with a publication date and a training-compute estimate.
- Fit $\log_{10} C = a + b\,t$ by least squares, separately for models published before 2010 and from 2010 on. The slope $b$ gives the growth factor per year, $10^{b}$, and the doubling time, $\log_{10}2 / b$ years.
- Check the split: scan every break year from 2000 to 2018 and compare the residual sum of squares of the two-line fit with a single line.
- Check the post-2010 rate on "record-setters" only: models that used more compute than any model before them.

### 2. Gradient descent as a dynamical system - `src/analysis_gradient.py`

The learning problem is fitting the post-2010 trend line $y = \theta_0 + \theta_1 x$ ($x$ = years since 2010, $y = \log_{10} C$) by minimising the mean squared error $L(\theta)$.

- **The gradient flow is a linear system.** For this loss, $\nabla L(\theta) = H(\theta - \theta^*)$ with the constant matrix $H = \tfrac{2}{n}X^\top X$, so with $e = \theta - \theta^*$:

$$\frac{de}{ds} = -H e, \qquad e(s) = c_1 e^{-\lambda_1 s} v_1 + c_2 e^{-\lambda_2 s} v_2$$

  where $\lambda_i, v_i$ are the eigenvalues and eigenvectors of $H$. Both eigenvalues are positive, so the best fit $\theta^*$ is a **stable node**.
- **Learning paths (Figure 2).** Map the loss landscape, the downhill direction $-\nabla L$ (the vector field) and the path gradient descent takes from a starting line to the best fit.
- **Gradient descent is Euler's method** with step size $\eta$ (the learning rate): $e_{k+1} = (I - \eta H)e_k$. It converges only if $|1 - \eta\lambda_i| < 1$ for both eigenvalues, i.e. $\eta < 2/\lambda_{\max}$. Test this just below and just above the limit.
- **Rescaling (Figure 3).** Repeat with $x$ rescaled to mean 0 and standard deviation 1, and compare the eigenvalues and the number of steps needed to get within 1% of the best fit.

## Main findings

*To be added after the analyses are complete.*

## Limitations

- **Estimates, not measurements.** Most training-compute figures are estimates by Epoch AI from published information (hardware, training time, model size), with stated confidence levels.
- **Selection.** The database covers "notable" models (state of the art, highly cited or historically important), not all AI models, and recent models are easier to document than old ones.
- **Missing values.** Only 546 of the 1,102 models have a compute estimate; companies increasingly do not disclose training details.
- **Simple learning problem.** Gradient descent on a straight-line fit has a single bowl-shaped loss. Real neural networks have far more parameters and non-convex losses with many saddle points, so analysis 2 shows the mechanics of learning, not the full complexity.

## Repository structure

```
data/raw/                 source data (frozen copy)
src/fetch_data.py         downloads the data
src/common.py             data loading, figure style, saving figures
src/analysis_growth.py    analysis 1 -> fig1, results/growth_fits.csv, results/break_year_scan.csv
src/analysis_gradient.py  analysis 2 -> fig2, fig3, results/gradient_dynamics.csv, results/learning_runs.csv
src/run_all.py            runs both analyses in order
results/                  analysis outputs (CSV)
figures/                  exported figures (PDF)
docs/                     website source (GitHub Pages)
```

## Reproduce

```bash
pip install -r requirements.txt
python src/fetch_data.py   # optional: refresh the data
python src/run_all.py      # analyses, results/ and figures/
```
