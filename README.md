
# Heston & Longstaff–Schwartz Monte Carlo Dashboard

*Author:* Charvik Reddy Mukku  
*Duration:* 8 months (with pauses, learning, and refining)

<p align="center">
  <img src="images/heston simulation and payoff distribution charts on local.png" width="450"/>
</p>

## Introduction

This project implements a full Monte Carlo simulation workflow for portfolio pricing, risk metrics, Heston stochastic volatility, and American option pricing using the Longstaff–Schwartz method, topped off with an interactive Plotly dashboard.

It’s the culmination of 8 months of exploration, trial-and-error, and learning finance + programming concepts. During this journey, I did the following.
- Studied books and online resources on finance and stochastic models.
- Watched numerous YouTube tutorials to understand practical implementations.
- Discussed concepts with friends and family knowledgeable in finance.
## Acknowledgements

I heartily thanks my uncle and my friend Rishi for their extremely co-operative help on this otherwise nightmare of a project. Your support on helping me understand and implement the concepts used for this project is beyond words. The nights we spent together understanding and some mornings debugging was epic. Thank you so so much for your time.
## Primary Features

1. *Portfolio Simulation & Risk Metrics* — VaR, CVaR, PnL distributions.
2. *Heston Stochastic Volatility Model* — Monte Carlo simulations.
3. *American Option Pricing* — Longstaff–Schwartz method for optimal exercise.
4. *Interactive Dashboard* — Visualize simulations and results with Plotly.
5. *Tests* — `python -m unittest tests.test_heston` checks that the QE paths stay finite and that the old `full_exact` name still selects the Euler step.
## Schemes

`heston_mc.py` has two variance updates. `QE` is Andersen's quadratic-exponential step. `euler` is Euler-Maruyama with an absolute-value reflection so variance cannot go negative. It is not an exact Heston transition. Calling it `full_exact` still works and runs that same Euler step.

## Try it yourself!

1. Clone the repository:
```bash
git clone https://github.com/chadvik88/MonteCarloSimulation.git
cd MonteCarloSimulation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the dashboard. This simulates 5,000 paths and opens a Plotly figure:
```bash
python heston_longstaff_dashboard.py
```

4. Price a European call with the QE scheme. This prints the price and its Monte Carlo standard error:
```bash
python heston_mc.py --call --strike 100 --paths 8000
```

5. Run the tests:
```bash
python -m unittest tests.test_heston -v
```
