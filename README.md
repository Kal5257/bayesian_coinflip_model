# Bayesian Coin Flip Model with PyMC

This project demonstrates how to estimate the **bias** (probability of heads) of a coin using a **Bayesian statistical model** in [PyMC](https://www.pymc.io/).

It uses:
- **Beta distribution** for the prior on the coin bias \( \theta \)
- **Bernoulli distribution** for the likelihood of each flip
- **Markov Chain Monte Carlo (MCMC)** sampling to get the posterior distribution

---

## How it Works

1. **Simulate flips** (or use your own data).
2. **Model the bias** with a Beta(1, 1) prior (uniform — no initial assumption).
3. **Update the belief** after seeing data using Bayesian inference.
4. **Visualize the posterior** distribution of \( \theta \).

Example output: (view posterior_theta.png)


