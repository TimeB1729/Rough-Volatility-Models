import numpy as np
import pandas as pd
from scipy.stats import linregress


def compute_structure_functions(
    series,
    q_values=(0.5, 1, 1.5, 2, 3),
    max_lag=20
):
    """
    Compute empirical structure functions of a time series.

    Parameters
    ----------
    series : array-like
        Observed log-volatility process.
    q_values : array-like
        Positive moment orders.
    max_lag : int
        Maximum temporal lag.

    Returns
    -------
    pd.DataFrame
        Structure functions indexed by temporal lag,
        with moment orders as columns.
    """

    X = np.asarray(series, dtype=float)
    q_values = np.asarray(q_values, dtype=float)

    if X.ndim != 1:
        raise ValueError("Input must be one-dimensional.")

    if not np.isfinite(X).all():
        raise ValueError("Series contains non-finite values.")

    if (q_values <= 0).any() or not np.isfinite(q_values).all():
        raise ValueError("Moment orders must be finite and positive.")

    if not isinstance(max_lag, (int, np.integer)):
        raise ValueError("max_lag must be an integer.")

    if not 2 <= max_lag < len(X):
        raise ValueError("Invalid maximum lag.")

    lags = np.arange(1, max_lag + 1)

    moments = np.empty((len(lags), len(q_values)))

    for i, delta in enumerate(lags):

        increments = np.abs(X[delta:] - X[:-delta])

        for j, q in enumerate(q_values):

            moments[i, j] = np.mean(increments**q)

    return pd.DataFrame(
        moments,
        index=pd.Index(lags, name="Lag"),
        columns=pd.Index(q_values, name="q")
    )
    
def estimate_scaling_exponents(structure_functions):
    """
    Estimate scaling exponents using log-log regression.

    Parameters
    ----------
    structure_functions : pd.DataFrame
        Empirical moments indexed by temporal lag.

    Returns
    -------
    pd.DataFrame
        Estimated scaling exponents and diagnostics.
    """

    lags = structure_functions.index.to_numpy(dtype=float)
    log_lags = np.log(lags)

    results = []

    for q in structure_functions.columns:

        moments = structure_functions[q].to_numpy(dtype=float)

        if (moments <= 0).any() or not np.isfinite(moments).all():
            raise ValueError(f"Invalid structure function for q={q}.")

        log_moments = np.log(moments)

        regression = linregress(
            log_lags,
            log_moments
        )

        results.append({
            "q": q,
            "zeta": regression.slope,
            "intercept": regression.intercept,
            "R_squared": regression.rvalue**2,
            "H_q": regression.slope / q
        })

    return pd.DataFrame(results).set_index("q")

def estimate_hurst(scaling_results):
    """
    Estimate the Hurst exponent from scaling exponents
    using least squares through the origin.
    """

    q = scaling_results.index.to_numpy(dtype=float)
    zeta = scaling_results["zeta"].to_numpy(dtype=float)

    H = np.dot(q, zeta) / np.dot(q, q)

    return float(H)