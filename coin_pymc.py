import numpy as np
import pymc as pm
import arviz as az

def run():
    # --- data ---
    np.random.seed(42)
    true_theta = 0.65
    n_flips = 50
    data = np.random.binomial(1, true_theta, size=n_flips)
    heads = data.sum(); tails = len(data) - heads
    print(f"Observed: {heads} heads, {tails} tails (n={len(data)})")

    # --- model ---
    with pm.Model() as model:
        theta = pm.Beta("theta", alpha=1.0, beta=1.0)
        y = pm.Bernoulli("y", p=theta, observed=data)

      
        idata = pm.sample(
            draws=2000, tune=1000, chains=2, cores=1,
            target_accept=0.9, random_seed=123, progressbar=True
        )

    print("\nPosterior summary for theta:")
    print(az.summary(idata, var_names=["theta"], hdi_prob=0.95))

    # plot
    try:
        import matplotlib.pyplot as plt
        az.plot_posterior(idata, var_names=["theta"], hdi_prob=0.95)
        plt.title("Posterior of coin bias θ")
        plt.tight_layout()
        plt.savefig("posterior_theta.png", dpi=140)
        print("\nSaved posterior plot to posterior_theta.png")
    except Exception as e:
        print("\n(Plotting skipped:", e, ")")

if __name__ == "__main__":
    run()
