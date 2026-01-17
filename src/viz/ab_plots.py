
import matplotlib.pyplot as plt
import arviz as az

def plot_posterior(trace):
    az.plot_posterior(trace, var_names=["delta"])
    plt.show()
