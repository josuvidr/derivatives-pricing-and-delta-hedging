import numpy as np
from scipy.stats import norm


def black_scholes_call(S0, K, T, r, sigma):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    call_price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price


def monte_carlo_call(S0, K, T, r, sigma, n_sim):
    Z = np.random.normal(size=n_sim)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    payoff = np.maximum(ST - K, 0)
    return np.exp(-r * T) * np.mean(payoff)


if __name__ == "__main__":
    S0 = 100
    K = 100
    T = 1
    r = 0.05
    sigma = 0.2
    n_sim = 100000

    bs_price = black_scholes_call(S0, K, T, r, sigma)
    mc_price = monte_carlo_call(S0, K, T, r, sigma, n_sim)

    print(f"Black-Scholes Price: {bs_price:.4f}")
    print(f"Monte Carlo Price: {mc_price:.4f}")
