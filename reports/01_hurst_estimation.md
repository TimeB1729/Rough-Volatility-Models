# Hurst Exponent Estimation in Financial Volatility

*Rough Volatility Models | Notebook 01 | Mathematical and empirical reference*

## Abstract

This study implements moment-based estimation of volatility roughness, motivated by Gatheral, Jaisson and Rosenbaum (2018). Daily OHLC data are transformed into Parkinson log-volatility, and empirical absolute increment moments are fitted using two successive regressions. For 1,235 NIFTY 50 observations from 2021-12-13 to 2026-12-11, the estimated Hurst exponent is 0.041653. Moment-order consistency is strong, but lag sensitivity, local scaling fluctuations and heterogeneous cross-market fits motivate further validation. The estimates describe observed proxies, not identified latent volatility parameters.

## 1. Mathematical foundations

### 1.1 Asset price dynamics: geometric Brownian motion

Let $S_t>0$ denote the price of a financial asset. On a filtered probability space carrying a standard Brownian motion $W_t$, the classical geometric Brownian motion (GBM) model is

$$
dS_t=\mu S_t\,dt+\sigma S_t\,dW_t,\qquad S_0>0,
$$

where $\mu$ is the instantaneous expected rate of return and $\sigma>0$ is the constant volatility coefficient. By Itô's formula,

$$
d\log S_t=(\mu-\tfrac12\sigma^2)dt+\sigma\,dW_t,
$$

and hence

$$
S_t=S_0\exp\{(\mu-\tfrac12\sigma^2)t+\sigma W_t\}.
$$

In particular, log returns over an interval of length $d$ are Gaussian with variance $\sigma^2d$. The parameter $\sigma$ measures the instantaneous standard deviation per square root of time, rather than the standard deviation of the price level itself.

### 1.2 From constant volatility to stochastic spot volatility

Constant volatility cannot capture the empirically observed clustering and evolution of return variability. A natural generalization replaces the constant coefficient by a positive adapted stochastic process $\sigma_t$:

$$
\frac{dS_t}{S_t}=\mu_t\,dt+\sigma_t\,dW_t.
$$

Assume the coefficients satisfy the usual integrability conditions for the stochastic integrals. This is a stochastic-volatility price model, not GBM with constant coefficients. Its log-price dynamics are

$$
d\log S_t=(\mu_t-\tfrac12\sigma_t^2)dt+\sigma_t\,dW_t.
$$

Here $\sigma_t$ is **spot volatility**, and $V_t=\sigma_t^2$ is spot variance. The quadratic variation of log price is

$$
[\log S]_t=\int_0^t\sigma_s^2\,ds.
$$

Thus the integrated variance over $[t,t+d]$ is $\int_t^{t+d}\sigma_s^2 ds$, distinct from spot variance at a single instant. Under suitable sampling conditions, realized variance (the sum of squared intraday log returns) estimates this integrated quantity. Daily OHLC data instead provide a range-based proxy. Neither is a direct observation of spot volatility.

To enforce positivity while modelling volatility on an unrestricted real-valued scale, define

$$
X_t=\log\sigma_t,\qquad \sigma_t=e^{X_t},\qquad V_t=e^{2X_t}.
$$

The modelling problem now becomes specifying the dynamics of $X_t$. The price-driving Brownian motion and the volatility-driving process need not be independent; leverage effects may be incorporated through their dependence. Our marginal roughness estimator does not specify or estimate that joint dependence.

### 1.3 Classical mean-reverting log-volatility: the OU process

A natural starting point is the Ornstein–Uhlenbeck (OU) model

$$
dX_t=-\alpha(X_t-m)dt+\nu\,dB_t,
$$

where $\alpha>0$ is the mean-reversion rate, $m\in\mathbb R$ is the long-run log-volatility level, $\nu>0$ controls fluctuations of log-volatility, and $B_t$ is standard Brownian motion. Its solution is

$$
X_t=m+e^{-\alpha t}(X_0-m)+\nu\int_0^t e^{-\alpha(t-s)}dB_s.
$$

With stationary initialization, $X_t\sim N(m,\nu^2/(2\alpha))$ and

$$
\operatorname{Cov}(X_t,X_{t+d})=\frac{\nu^2}{2\alpha}e^{-\alpha |d|}.
$$

Consequently, the stationary increment variance is $\nu^2(1-e^{-\alpha d})/\alpha\sim\nu^2d$ as $d\downarrow0$. Mean reversion governs long-horizon behaviour, but the Brownian driver determines local roughness with exponent $1/2$. To model rougher paths without abandoning mean reversion, replace the Brownian driver by fractional Brownian motion.

### 1.4 Fractional Brownian motion and the Hurst exponent

Fractional Brownian motion (fBm) is a centered Gaussian process $B_t^H$, $H\in(0,1)$, with covariance

$$
R_H(t,s)=\tfrac12(t^{2H}+s^{2H}-|t-s|^{2H}).
$$

It has stationary increments, $B_{t+d}^H-B_t^H\sim N(0,d^{2H})$, and self-similarity $\{B_{at}^H\}\overset{d}{=}\{a^HB_t^H\}$ in finite-dimensional distributions. Both follow from the covariance and Gaussianity. Paths are almost surely locally Hölder continuous for every order below $H$, but not for orders above $H$. At $H=1/2$ the process is standard Brownian motion.

Unit increments form stationary fractional Gaussian noise with covariance

$$
\gamma_H(k)=\tfrac12(|k+1|^{2H}+|k-1|^{2H}-2|k|^{2H}).
$$

Adjacent increment correlation is $2^{2H-1}-1$. Increments are anti-persistent for $H<1/2$, independent at $H=1/2$, and persistent for $H>1/2$. Anti-persistence does not imply stationarity or mean reversion of fBm levels.

### 1.5 Fractional Ornstein–Uhlenbeck (fOU) process

Replacing the OU driver by fBm yields the fractional Langevin equation

$$
dX_t=-\alpha(X_t-m)dt+\nu\,dB_t^H.
$$

For clarity, this notation means the additive integral equation

$$
X_t-X_s=-\alpha\int_s^t(X_u-m)du+\nu(B_t^H-B_s^H).
$$

For $H\ne1/2$, fBm is not a semimartingale, so the differential notation is not an ordinary Itô SDE driven by fBm. Here the noise is additive and the deterministic exponential kernel permits a pathwise integration-by-parts interpretation of the solution:

$$
X_t=m+e^{-\alpha(t-s)}(X_s-m)+\nu\int_s^t e^{-\alpha(t-u)}dB_u^H.
$$

Using a two-sided fBm, the stationary solution is

$$
X_t=m+\nu\int_{-\infty}^t e^{-\alpha(t-u)}dB_u^H.
$$

This is a stationary Gaussian process with mean $m$ and variance $\nu^2\Gamma(2H+1)/(2\alpha^{2H})$. At $H=1/2$ it reduces to the classical stationary OU process. Unlike fBm levels, fOU levels are stationary. The mean-reversion parameter controls the characteristic time scale $1/\alpha$, whereas $H$ controls local path regularity. The covariance is not generally exponential when $H\ne1/2$.

### 1.6 Rough fractional stochastic volatility (RFSV)

The RFSV model of Gatheral, Jaisson and Rosenbaum (2018) uses stationary fOU dynamics for log-volatility with $H<1/2$, empirically motivated by estimates near 0.1. In the notation of this report, its volatility specification is

$$
\sigma_t=\exp(X_t),\qquad X_t=m+\nu\int_{-\infty}^t e^{-\alpha(t-u)}dB_u^H.
$$

Combined with the stochastic-volatility price equation above, this gives a model with positive volatility, mean-reverting log-volatility and rough local paths. The parameters have distinct roles:

| Parameter | Interpretation |
|---|---|
| $m$ | Long-run mean of log spot volatility |
| $\alpha$ | Mean-reversion rate (inverse time scale) |
| $\nu$ | Scale of fractional log-volatility fluctuations |
| $H$ | Local roughness exponent |

The rough regime is $0<H<1/2$. This is distinct from classical long-memory fractional stochastic volatility models with $H>1/2$. RFSV here refers to the fOU-based model, not the rough Bergomi or rough Heston specifications. Our notebook estimates only the scaling parameter; it does not calibrate the full RFSV model or price derivatives.

### 1.7 Local increment approximation

The bridge from RFSV to the estimator follows directly from the fractional Langevin equation:

$$
X_{t+d}-X_t=\nu(B_{t+d}^H-B_t^H)-\alpha\int_t^{t+d}(X_u-m)du.
$$

The fractional increment has standard deviation $\nu d^H$, while the integrated mean-reversion term is of order $d$ in mean square for stationary fOU. Since $H<1$, the latter is asymptotically smaller at short lags. Thus

$$
X_{t+d}-X_t\approx\nu(B_{t+d}^H-B_t^H).
$$

More precisely, for fixed parameters and $d\downarrow0$, the difference between these two increments is $o_{L^2}(d^H)$. The normalized log-volatility increment converges in distribution to $N(0,\nu^2)$. Because stationary fOU increments are centered Gaussian, their absolute moments consequently satisfy

$$
\mathbb E|X_{t+d}-X_t|^q\sim \nu^q C_q d^{qH},\qquad q>0.
$$

No full proof of the fOU scaling result is needed here. The essential distinction is that the approximation concerns local increments, not global log-volatility levels. At sufficiently long lags, stationary fOU increment variance is bounded, so a single power law cannot hold over arbitrarily large scales. The small-lag regime is relative to the mean-reversion time scale; daily lags 1–20 are an empirical modelling choice, not a guarantee of asymptotic validity. Gatheral et al. exploit slow mean reversion to motivate fBm-like behaviour over practical observation horizons.

### 1.8 Absolute Gaussian moments and moment scaling

For $q>0$, the absolute Gaussian moment gives

$$
E|B_{t+d}^H-B_t^H|^q=C_qd^{qH},\qquad C_q=\frac{2^{q/2}\Gamma((q+1)/2)}{\sqrt\pi}.
$$

The identity follows by writing the increment as $d^HZ$ for standard normal $Z$ and integrating its absolute moment. For scaled fBm, the multiplicative constant becomes $\nu^q C_q$.

The preceding scaling law concerns latent spot log-volatility. In the empirical sections below, the notation $X_t$ is reused for observed log-volatility proxies; this is a working substitution, not an equality between latent and observed processes.

## 2. Data and volatility proxies

Daily adjusted OHLC observations are retrieved using yfinance, sorted, deduplicated and filtered for missing values. The baseline uses a moving five-year period; fixed dates and preserved data snapshots are preferable for replication. Lags count observations (trading sessions for equities), not elapsed calendar days. Dropping missing sessions can compress the time axis and should be audited.

Closing-price log returns are $r_t=\log P_t-\log P_{t-1}$. Absolute returns are an alternative volatility proxy, but the baseline uses Parkinson's range-based daily variance:

$$
\widehat\sigma_t^2=\frac{[\log(P_t^{high}/P_t^{low})]^2}{4\log 2},\qquad X_t=\log\widehat\sigma_t.
$$

The range estimator avoids overlapping rolling-window smoothing but relies on idealized intraday diffusion assumptions and does not capture overnight movements directly. It is not a direct observation of instantaneous volatility. Nonpositive or nonfinite volatility values must be investigated before logarithmic transformation; no arbitrary epsilon is added. Price positivity and high-low consistency should also be checked. Constant annualization factors shift log-volatility by a constant and leave increments unchanged.

## 3. Statistical estimation

### 3.1 Empirical structure functions

For $N$ observations and integer lag $d<N$,

$$
m(q,d)=\frac1{N-d}\sum_{t=1}^{N-d}|X_{t+d}-X_t|^q.
$$

The baseline moment orders are $Q=(0.5,1,1.5,2,3)$ and lags are $1,\ldots,20$. All overlapping increments are used. Under the scaling approximation, $m(q,d)\approx K_qd^{qH}$.

### 3.2 First-stage regression

Set $x_d=\log d$, $y_{q,d}=\log m(q,d)$. For each moment order fit $y_{q,d}=c_q+\zeta(q)x_d+e_{q,d}$ by OLS with intercept:

$$
\widehat\zeta(q)=\frac{\sum_d(x_d-\bar x)(y_{q,d}-\bar y_q)}{\sum_d(x_d-\bar x)^2}.
$$

The fitted intercept, descriptive $R^2$, and moment-specific estimate $\widehat H_q=\widehat\zeta(q)/q$ are retained. Positive finite moments are required. Residual plots help detect curvature or departures from a single scaling law.

### 3.3 Second-stage regression

Under monofractal scaling, $\zeta(q)=qH$. The through-origin least-squares estimator minimizes $\sum_j(\widehat\zeta(q_j)-q_jh)^2$ and is

$$
\widehat H=\frac{\sum_jq_j\widehat\zeta(q_j)}{\sum_jq_j^2}.
$$

No clipping to $(0,1)$ is applied; inadmissible estimates are diagnostic. An unconstrained fit $\widehat\zeta(q)=\alpha+hq$ and the equal-weight mean of $\widehat H_q$ are comparison diagnostics.

### 3.4 Implicit weighting

The baseline estimator is a weighted mean of moment-specific estimates, with $w_j=q_j^2/\sum_kq_k^2$. For the selected orders the weights are 1.52%, 6.06%, 13.64%, 24.24%, and 54.55%. Higher moments can be sensitive to extremes. Equal weighting is not necessarily optimal either. For a known positive-definite covariance matrix $\Sigma$ of the scaling estimates, a candidate GLS estimator is $(q^T\Sigma^{-1}\widehat\zeta)/(q^T\Sigma^{-1}q)$; its practical estimation and performance remain future work.

### 3.5 Diagnostics and uncertainty

Inspect log-log fits, scaling function proportionality, moment-specific estimates, unconstrained intercept and first-stage residuals. Moments share overlapping increments and are dependent across lags and orders. Ordinary regression standard errors and p-values are not automatically justified. High $R^2$ is not a confidence level or proof of fBm dynamics. No formal confidence interval or hypothesis test is reported.

## 4. Empirical findings

### 4.1 NIFTY 50 baseline

- Ticker: `^NSEI`; dates: 2021-12-13 through 2026-12-11; N = 1235.
- Parkinson log-volatility mean: -5.234274; sample SD: 0.468345; minimum: -6.412462; maximum: -2.969919.
- Baseline H = 0.041653.

| q | Scaling exponent | Intercept | First-stage R² | H_q |
|---:|---:|---:|---:|---:|
|0.5|0.020864|-0.515843|0.747481|0.041727|
|1|0.043177|-0.867990|0.839658|0.043177|
|1.5|0.064497|-1.110172|0.861309|0.042998|
|2|0.084593|-1.269837|0.846363|0.042297|
|3|0.122580|-1.400840|0.745819|0.040860|

| Diagnostic | Value |
|---|---:|
| Constrained H |0.041653|
| Unconstrained H |0.040579|
| Unconstrained intercept |0.002215|
| Equal-weight H |0.042212|
| Unconstrained scaling-function R² |0.998654|
| Mean first-stage R² |0.808126|
| Minimum first-stage R² |0.745819|
| Moment-specific H sample SD |0.000951|

The moment-specific estimates are close, and the equal-weight estimate differs from the baseline by about 1.34%. Intermediate orders have better first-stage fits than the extremes. Lag-one moments lie below fitted lines for all orders in the supplied plot. The second-stage proportionality is strong descriptively, but the shared data can induce common bias. The estimate is smaller than the commonly cited rough-volatility benchmark near 0.1; differences in proxies and samples prevent direct latent-roughness comparisons.

### 4.2 Local scaling

Define $H_\text{eff}(q,d)=\frac{1}{q} \frac{\partial\log m(q,d)}{\partial\log d}$. 
The adjacent-lag finite difference at geometric midpoint $d_i^*=\sqrt{d_i d_{i+1}}$ is

$$
\widehat H_\text{eff}(q,d_i^*)=\frac{\log m(q,d_{i+1})-\log m(q,d_i)}{q(\log d_{i+1}-\log d_i)}.
$$

The supplied plot ranges approximately from -0.48 to 0.65, with larger fluctuations at longer lags. For consecutive integer lags, $1/\log(1+1/d)\sim d$, amplifying perturbations in log-moment differences. At lag 19 this factor is about 13.5 times its lag-one value. Negative local slopes are not valid negative fBm parameters. Local regression over several lags is a candidate alternative. Scale dependence is not time dependence and cannot establish change-points.

### 4.3 Maximum-lag sensitivity

Recompute both regressions for nested lag ranges $1,\ldots,L$, $L=5,\ldots,40$, reusing the full structure-function matrix. The supplied plot shows H around 0.062–0.067 at L=5–8, declining toward 0.039–0.045 at L=16–40. The baseline L=20 lies within this relatively stable region. Mean first-stage R² peaks near L=8 (about 0.905), not at the baseline. Selecting lags by maximum R² alone is not justified. Nested estimates are dependent; apparent stabilization is not independent validation. Values outside the baseline are approximate visual readings, not exported numerical results.

### 4.4 Cross-market exploration

| Market | Ticker | N | H | Mean first-stage R² |
|---|---|---:|---:|---:|
| NIFTY 50 | ^NSEI |1235|0.041653|0.808126|
| S&P 500 | ^GSPC |1255|0.093542|0.960361|
| NASDAQ-100 | ^NDX |1255|0.072239|0.888790|
| Gold futures | GC=F |1258|0.056081|0.820014|
| Bitcoin | BTC-USD |1827|0.053217|0.239195|

All estimates are below 0.1. S&P 500 has the strongest fit; Bitcoin has a particularly weak fit despite a small slope. Different calendars, sample sizes, liquidity, market structures and futures rolls prevent straightforward comparisons. No statistical significance of market differences is established.

## 5. Measurement-error counterexample

Suppose $Y_t=\nu B_t^H+\epsilon_t$, where errors are iid centered Gaussian with variance $\tau^2$ and independent of fBm. Then increments have variance $\nu^2d^{2H}+2\tau^2$ and

$$
E|Y_{t+d}-Y_t|^q=C_q(\nu^2d^{2H}+2\tau^2)^{q/2}.
$$

Differentiating the log population moment gives

$$
H_\text{eff}(d)=H\frac{\nu^2d^{2H}}{\nu^2d^{2H}+2\tau^2}.
$$

This is attenuated for positive noise variance and independent of q. Indeed, with identical regression lags and weights, population log-moment slopes remain exactly proportional to q even though the fitted H is below the latent H. This is a counterexample to using second-stage linearity as evidence of accuracy. It does not establish Gaussian noise in Parkinson estimates, nor does it predict the observed downward maximum-lag sensitivity: in this simple population model the effective slope increases with lag. A candidate noise-aware fit is $m(2,d)\approx a d^{2H}+b$; identifiability and finite-sample performance require study.

## 6. Implementation and reproducibility

The notebook uses NumPy, Pandas, SciPy, Matplotlib and yfinance. Its modular functions are `fetch_data`, `compute_log_returns`, `estimate_volatility`, `compute_log_volatility`, `compute_structure_functions`, `estimate_scaling_exponents`, `estimate_hurst`, `analyze_ticker`, and `compute_local_hurst`. The pipeline returns market data, returns, volatility, log-volatility, structure functions, scaling estimates, H and diagnostics. Record package versions, fixed date bounds, data retrieval date, adjustment settings and missing-data handling. Preserve derived CSV outputs and permitted local data snapshots. The executed notebook, package versions, raw data and residual plot were not supplied for this report; numerical results are transcribed from the user's consolidated output and plot interpretations are based on four supplied figures. No independent live-data replication was performed.

## 7. Limitations and research agenda

Notebook 02: simulate fBm with known H, measure bias, variance, MSE and sampling distributions; evaluate interval coverage only after defining an interval method. Notebook 03: study measurement error, proxy construction, sample size, lag range, moment weighting, missing observations, outliers and local slope estimation. Notebook 04: calibrate changepoint tests under constant H and distinguish genuine changes from changes in noise, scale or level. Notebook 05: compare markets under harmonized sampling and uncertainty assessment. These are planned investigations, not established novel contributions.

## 8. Conclusion

Notebook 01 establishes a reusable descriptive estimator and documents strong apparent roughness in the NIFTY 50 Parkinson log-volatility series. Consistency across moment orders coexists with scale sensitivity and imperfect first-stage fits. The central unresolved issue is whether the estimator recovers latent roughness under realistic observation conditions. The next stage is simulation-based validation, before formal robustness or changepoint claims.

## References

1. Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). Volatility is rough. *Quantitative Finance*, 18(6), 933–949. https://arxiv.org/abs/1410.3394
2. Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61–65.
3. Cont, R., & Das, P. (2024). Rough volatility: Fact or artefact? *Sankhyā B*.

