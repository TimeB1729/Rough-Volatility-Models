# Monte Carlo Validation of Hurst Exponent Estimation

*Rough Volatility Models | Notebook 02 | Mathematical and empirical reference*

## Abstract

Notebook 01 developed a two-stage moment-scaling estimator of the roughness of financial log-volatility. Its application to 1,235 NIFTY 50 Parkinson log-volatility observations gave a Hurst estimate of 0.041653, but the latent parameter was unknown. This study validates the estimator using controlled Gaussian simulations, investigates its finite-sample and consistency properties, constructs confidence sets by Monte Carlo test inversion, and examines the effects of using the local fBm approximation under stationary fractional Ornstein–Uhlenbeck (fOU) dynamics. The main experiments comprise 35,000 clean fractional Brownian motion (fBm) trajectories across 35 configurations and 16,000 stationary fOU trajectories across 16 configurations, plus auxiliary simulation and calibration experiments. Under clean fBm, bias is small in the rough regime and empirical dispersion decreases approximately at the root-N rate. Monte Carlo confidence sets achieve mean pointwise coverage 95.06%. Under fOU, the estimator instead targets a finite-scale population slope, which can be much smaller than the latent Hurst parameter. At true H = 0.1 and mean-reversion rate 0.2 per observation interval, the population target is 0.036609 and the simulated mean estimate is 0.036084, despite no measurement error. This demonstrates that precise estimation of apparent roughness does not necessarily identify latent roughness.

## 1. Foundations and research objectives

### 1.1 From asset prices to fractional stochastic volatility

The classical geometric Brownian motion model is

$$
dS_t=\mu S_t\,dt+\sigma S_t\,dW_t.
$$

Its constant volatility coefficient is replaced in a stochastic-volatility model by a positive adapted process:

$$
\frac{dS_t}{S_t}=\mu_t\,dt+\sigma_t\,dW_t,
\qquad
d\log S_t=(\mu_t-\tfrac12\sigma_t^2)dt+\sigma_t\,dW_t.
$$

The spot variance is $\sigma_t^2$, while the integrated variance over an interval is $\int_t^{t+\Delta}\sigma_s^2ds$. Daily volatility proxies such as Parkinson volatility are not direct observations of instantaneous volatility.

Let $X_t=\log\sigma_t$, so $\sigma_t=e^{X_t}>0$. The classical Ornstein–Uhlenbeck (OU) model for log-volatility is

$$
dX_t=-\alpha(X_t-m)dt+\nu\,dB_t.
$$

Replacing Brownian motion by fractional Brownian motion yields the fractional Langevin equation

$$
X_t-X_s=-\alpha\int_s^t(X_u-m)du+
\nu(B_t^H-B_s^H).
$$

For a two-sided fBm, the stationary solution is

$$
X_t=m+\nu\int_{-\infty}^t e^{-\alpha(t-u)}dB_u^H.
$$

Here $m$ is the long-run log-volatility level, $\nu>0$ the fluctuation scale, $\alpha>0$ the mean-reversion rate, and $H\in(0,1)$ the local regularity parameter. The rough fractional stochastic volatility (RFSV) model of Gatheral, Jaisson and Rosenbaum uses this log-volatility specification with $H<1/2$. The additive Langevin equation is not an ordinary Itô SDE driven by fBm when $H\ne1/2$.

The fractional increment has $L^2$ order $\Delta^H$, whereas the integrated stationary mean-reversion term has $L^2$ order $\Delta$. Consequently, at small lags,

$$
X_{t+\Delta}-X_t\approx\nu(B_{t+\Delta}^H-B_t^H).
$$

This is the bridge from the RFSV model to the fBm-based estimator. It does not assert that fOU levels globally follow fBm.

### 1.2 Fractional Brownian motion

A standard fBm is a centered Gaussian process with $B_0^H=0$ and covariance

$$
R_H(s,t)=\tfrac12(s^{2H}+t^{2H}-|t-s|^{2H}).
$$

Its increments are stationary, and

$$
B_{t+\Delta}^H-B_t^H\sim N(0,\Delta^{2H}),
\qquad
\{B_{at}^H\}\overset d=\{a^HB_t^H\}.
$$

The second equality is in finite-dimensional distributions. Local Hölder regularity is governed by $H$. Unit increments are stationary fractional Gaussian noise (fGn) with covariance

$$
\gamma_H(k)=\tfrac12(|k+1|^{2H}+|k-1|^{2H}-2|k|^{2H}).
$$

At lag one, $\gamma_H(1)=2^{2H-1}-1$. For $H<1/2$, increments are anti-persistent; at $H=1/2$ they are independent; for $H>1/2$ they are persistent. This is not a statement about stationarity of fBm levels. The marginal variance at time one is unity for every $H$.

For $q>0$,

$$
E|B_{t+\Delta}^H-B_t^H|^q
=C_q\Delta^{qH},
\quad C_q=\frac{2^{q/2}\Gamma((q+1)/2)}{\sqrt\pi}.
$$

Our investigation asks (i) whether the empirical two-stage estimator recovers known $H$ under this exact scaling model; (ii) how bias and dispersion change with sample size; (iii) whether confidence sets achieve nominal coverage; and (iv) how inference changes under the actual stationary fOU model.

## 2. Estimator and Monte Carlo methodology

### 2.1 Two-stage estimation

For an observed sequence $X_1,\ldots,X_N$, define

$$
m_N(q,d)=\frac{1}{N-d}\sum_{t=1}^{N-d}|X_{t+d}-X_t|^q.
$$

For each moment order $q$, fit $\log m_N(q,d)=c_q+\zeta(q)\log d+e_{q,d}$ using OLS with an intercept, over lags $d=1,\ldots,L$. Under exact scaling, $\zeta(q)=qH$.

The second-stage through-origin estimate is

$$
\widehat H=\frac{\sum_j q_j\widehat\zeta(q_j)}{\sum_j q_j^2}.
$$

Throughout the main experiments, $q=(0.5,1,1.5,2,3)$ and $L=20$, as in Notebook 01. This is also a weighted mean of moment-specific estimates $\widehat H_q=\widehat\zeta(q)/q$, with weights $q^2/\sum q_j^2$. Conventional independent-observation OLS variance formulas are not appropriate for the overlapping empirical moments.

### 2.2 Exact location-scale invariance

For $Y_t=a+bX_t$, $b\ne0$,

$$
m_Y(q,d)=|b|^qm_X(q,d).
$$

Taking logarithms adds only $q\log|b|$ to the regression response. Both regression slopes and the aggregate Hurst estimate are unchanged. Numerically, a test trajectory gave 0.085411 under the original, shifted, rescaled, jointly shifted-rescaled and sign-reversed transformations. Maximum observed difference was $4.16\times10^{-17}$. Hence standardized fBm and stationary fOU may be used without choosing a particular volatility level or amplitude.

### 2.3 Vectorized estimator

Write $x_d=\log d$ and $a_d=(x_d-\bar x)/\sum_k(x_k-\bar x)^2$. Then

$$
\widehat\zeta(q)=\sum_da_d\log m_N(q,d),
\qquad
\widehat H=\frac{\sum_j\sum_d q_j a_d\log m_N(q_j,d)}{\sum_jq_j^2}.
$$

This removes repeated calls to regression routines. The implementation computes increments using NumPy slicing, obtains a path-by-order-by-lag tensor of log moments and performs both regressions through matrix products. The original estimator was imported from the Notebook 01 module; numerical equivalence was confirmed by `np.allclose` on test paths. Estimates are not artificially clipped to $(0,1)$.

### 2.4 Monte Carlo performance measures

For $M$ independent replicates $\widehat H_i$ under known $H$,

$$
\overline H=M^{-1}\sum_i\widehat H_i,
\quad \widehat b=\overline H-H,
\quad s^2=(M-1)^{-1}\sum_i(\widehat H_i-\overline H)^2.
$$

$$
\widehat{\mathrm{MSE}}=M^{-1}\sum_i(\widehat H_i-H)^2,
\qquad \mathrm{RMSE}=\sqrt{\widehat{\mathrm{MSE}}}.
$$

The exact finite-replication decomposition is $\widehat{\mathrm{MSE}}=((M-1)/M)s^2+\widehat b^2$. Relative RMSE is RMSE divided by the true parameter. The MC standard error of the estimated bias is $s/\sqrt M$; approximate bias error bars are $\widehat b\pm1.96s/\sqrt M$. These quantify uncertainty in the *simulation mean*, not uncertainty in an individual estimate. We also record empirical sampling quantiles and the rate of inadmissible estimates ($\widehat H\le0$ or $\widehat H\ge1$).

## 3. Exact finite-dimensional fBm simulation

### 3.1 Cholesky construction

For $N$ observations including the initial value zero, put $n=N-1$. Define the Toeplitz covariance matrix $\Sigma_{ij}=\gamma_H(|i-j|)$ for $n$ unit increments. If $\Sigma=LL^\top$ and $Z\sim N_n(0,I)$, then $G=LZ\sim N_n(0,\Sigma)$. The discrete fBm path is

$$
B_0^H=0,\qquad B_k^H=\sum_{i=1}^k G_i.
$$

At grid spacing $dt$, multiply the increments by $dt^H$. Cholesky decomposition requires cubic factorization and quadratic storage but is computed once per configuration; batched matrix products then generate independent paths. This is exact Gaussian finite-dimensional sampling up to floating-point error. It avoids approximate time stepping and extra libraries.

### 3.2 Numerical validation

- Maximum covariance reconstruction error: $2.220446049250313\times10^{-16}$; reconstruction check passed.
- For $H=0.1$, 2,000 paths of 250 observations produced empirical lag-zero increment second moment 0.998493 versus 1.000000, and lag-one covariance -0.425337 versus -0.425651.
- Maximum absolute covariance discrepancy across lags 0–20: 0.003253 (lag 16). Small sign reversals at long lags are unsurprising because theoretical covariances are close to zero.
- Simulated paths and covariance heatmaps exhibited the expected qualitative anti-persistence, Brownian independence, and persistence. Different vertical ranges of particular paths do not imply different variances at a fixed normalized endpoint.

The empirical covariance validation uses the known zero mean and pools within-path products. This is a descriptive numerical diagnostic, not  independently sampled lag products or a formal goodness-of-fit test.

## 4. Baseline fBm sampling distributions

The main baseline experiment used $N=1235$, seven true Hurst parameters and 1,000 independent replicates each (7,000 total). A preliminary pilot used 100 paths at H = 0.1.

| H | Mean Ĥ | Bias | SD | RMSE | MCSE bias | Q2.5% | Q97.5% |
|---:|---:|---:|---:|---:|---:|---:|---:|
| .05 | .049775 | -.000225 | .009161 | .009159 | .000290 | .033599 | .068829 |
| .10 | .099963 | -.000037 | .013838 | .013831 | .000438 | .073910 | .129204 |
| .20 | .199767 | -.000233 | .019444 | .019436 | .000615 | .161840 | .240245 |
| .30 | .299402 | -.000598 | .022889 | .022885 | .000724 | .254028 | .341935 |
| .50 | .496958 | -.003042 | .027864 | .028016 | .000881 | .441369 | .548156 |
| .70 | .696847 | -.003153 | .031549 | .031691 | .000998 | .637285 | .763709 |
| .90 | .881282 | -.018718 | .039217 | .043437 | .001240 | .804401 | .955904 |

No inadmissible estimates were observed in the 7,000 baseline paths. Bias is small relative to simulation uncertainty at H = .05, .1, .2 and .3. At .5, .7 and .9 the pointwise bias-to-MCSE ratios are approximately -3.45, -3.16 and -15.10; no multiple-testing adjustment is made. Absolute SD and RMSE increase over these seven configurations. Relative precision is poorer at very small H: RMSE/H is 18.32% at .05 and 13.83% at .1. Histograms are broadly unimodal, with noticeable downward displacement at .9; no formal normality conclusion is claimed.

| H | MSE | Fraction attributable to squared bias |
|---:|---:|---:|
| .05 | .000084 | .000603 |
| .10 | .000191 | .000007 |
| .20 | .000378 | .000143 |
| .30 | .000524 | .000682 |
| .50 | .000785 | .011790 |
| .70 | .001004 | .009897 |
| .90 | .001887 | .185687 |

Variance dominates the clean-data MSE, especially in the rough regime. These fractions are descriptive; squared estimated bias has its own Monte Carlo uncertainty.

### 4.1 Why bias can arise even under exact scaling

Although $E[m_N(q,d)]=C_qd^{qH}$, Jensen's inequality gives $E[\log m_N]\le\log E[m_N]$ whenever the expectations exist. Write $b(q,d)=E[\log m_N(q,d)]-\log E[m_N(q,d)]$. A second-order Taylor approximation is $b(q,d)\approx-\operatorname{Var}(m_N)/(2E[m_N]^2)$ when relative fluctuations are small. Hence

$$
\operatorname{Bias}(\widehat H)
=\frac{\sum_j q_j\sum_da_d b(q_j,d)}{\sum_jq_j^2}.
$$

The sign depends on the variation of Jensen bias across lags, not merely its negativity at each lag. Overlap contributes to the variance and covariance of empirical moments.

## 5. Consistency, sample size and convergence rates

### 5.1 Weak consistency at fixed lags

For fixed $q,d$, let $Y_t=|B_{t+d}^H-B_t^H|^q$ and $n=N-d$. By stationarity,

$$
\operatorname{Var}(m_N)=\frac{n\gamma_Y(0)+2\sum_{k=1}^{n-1}(n-k)\gamma_Y(k)}{n^2}.
$$

The covariance between fixed-lag Gaussian increments tends to zero as temporal separation grows. Their joint distribution converges to independent Gaussian marginals; uniform integrability follows from Gaussian moments (e.g. bound a moment of order greater than one of the product using Cauchy–Schwarz). Thus $\gamma_Y(k)\to0$. Cesàro averaging yields $\operatorname{Var}(m_N)\to0$, while its expectation equals $C_qd^{qH}$. Therefore $m_N\to C_qd^{qH}$ in $L^2$. The limit is positive. By the continuous mapping theorem for finitely many lags and orders, taking logarithms and both regressions gives

$$
\boxed{\widehat H_N\xrightarrow P H.}
$$

This proves weak consistency under ideal fBm with fixed finite lag and moment-order sets, not unbiasedness or a central limit theorem.

### 5.2 Factorial experiment

The baseline was reused at N = 1235. Four additional sample sizes were simulated independently across the seven H values, giving 35,000 main fBm realizations in total. All configurations retain lags 1–20. The following table gives RMSE (absolute parameter units).

| N | H=.05 | .10 | .20 | .30 | .50 | .70 | .90 |
|---:|---:|---:|---:|---:|---:|---:|---:|
|125|.029761|.042816|.059907|.076434|.091625|.108146|.112791|
|250|.020447|.028962|.042424|.051032|.063006|.066845|.080383|
|500|.013851|.020636|.029883|.036297|.043992|.049624|.058947|
|1235|.009159|.013831|.019436|.022885|.028016|.031691|.043437|
|2500|.006372|.009140|.014250|.015704|.019716|.024280|.036505|

Selected biases: at N=125, -0.001095 for H=.05, -0.003666 for H=.1, -0.020004 for H=.5, -0.061940 for H=.9; at N=2500, 0.000219, -0.000463, -0.001627 and -0.014811 respectively. Dispersion and RMSE fall with N for each sampled H. For .05, inadmissible estimate rates at N=125 and 250 were 2.6% and 0.1%; for .2 at N=125 the rate was 0.1%; all other rates in the reported factorial experiment were zero.

Relative RMSE for H=.05 falls from 59.52% at N=125 to 12.74% at N=2500; for H=.1 from 42.82% to 9.14%. Short rolling windows therefore entail appreciable intrinsic uncertainty even before model contamination.

### 5.3 Empirical convergence rates

Fitting $\log s_N=c-\beta\log N$ and the analogous log-RMSE regression over five sample sizes yields approximate rates (read from the supplied plot).

| H | SD decay exponent | RMSE decay exponent |
|---:|---:|---:|
|.05|.511|.511|
|.10|.503|.504|
|.20|.476|.481|
|.30|.517|.522|
|.50|.505|.511|
|.70|.470|.491|
|.90|.348|.377|

Rates are broadly compatible with the root-N benchmark in the rough region, but appreciably slower at H=.9. These are finite-range descriptive slopes, not proven asymptotic rates.

### 5.4 Theoretical motivation: dependence and moment convergence

For $H\ne1/2$, a second-order Taylor expansion gives $\gamma_H(k)\sim H(2H-1)k^{2H-2}$. For standard Gaussian increments, Isserlis' identity implies $\operatorname{Cov}(G_t^2,G_{t+k}^2)=2\gamma_H(k)^2$. Thus the squared-increment covariance has order $k^{4H-4}$ and the lag-one second-order empirical moment has variance order

$$
\operatorname{Var}(m_N(2,1))\asymp
\begin{cases}
N^{-1},&H<3/4,\\
N^{-1}\log N,&H=3/4,\\
N^{4H-4},&H>3/4.
\end{cases}
$$

At H=.5 the squared unit increments are iid and the first case holds directly. The three cases follow from summing covariances in the variance expression. This explains how persistence can slow convergence of individual empirical moments. It does not establish the actual Hurst estimator's asymptotic variance or law, since its combination of lagged moments can involve cancellations and cross-covariances.

## 6. Monte Carlo confidence sets

### 6.1 Test inversion and finite simulation calibration

To test a candidate $h$, simulate M independent estimates $T_1,\ldots,T_M$ under $H=h$ and the specified N. The observed estimate and calibration estimates are iid under the clean fBm null (location-scale invariance eliminates those nuisance parameters). Assuming a continuous distribution, its rank among M+1 estimates is uniform. Put $k=\lfloor\eta(M+1)/2\rfloor$ for significance level $\eta$; with at least one order statistic in each tail use the region

$$
A_N(h)=[T_{(k)},T_{(M+1-k)}].
$$

The marginal null acceptance probability is $1-2k/(M+1)$. Invert these tests:

$$
\mathcal C_{1-\eta}(\widehat H_{obs})=
\{h: \widehat H_{obs}\in A_N(h)\}.
$$

At the true parameter, coverage equals null acceptance. No normality, symmetry, or parameter-independent standard error is required. Coverage is marginal over independent calibration randomness and observations, not guaranteed conditional on any particular simulated calibration table.

### 6.2 Validation design and results

For each of the 35 fBm configurations, the first 500 independent simulations calibrated the acceptance region and the remaining 500 assessed coverage. At significance .05, k=12, so the theoretical marginal coverage is 95.2096%. Validation-rate MCSE is $\sqrt{\hat p(1-\hat p)/500}$ conditional on the calibration sample.

| N | H=.05 | .10 | .20 | .30 | .50 | .70 | .90 |
|---:|---:|---:|---:|---:|---:|---:|---:|
|125|97.6|95.8|96.4|94.6|97.2|96.0|93.0|
|250|95.8|94.4|93.6|95.0|94.4|94.8|95.2|
|500|94.2|95.6|94.0|95.8|94.4|93.8|95.0|
|1235|96.2|96.0|95.2|96.0|94.0|93.6|96.4|
|2500|95.2|95.0|93.8|94.6|95.8|94.8|93.8|

All entries are percentages. Mean coverage 95.0571%; range 93.0–97.6%. Results are broadly consistent with calibration under the assumed model; they do not prove coverage at every H and N.

### 6.3 NIFTY 50 illustration

For N=1235, a finer candidate grid was constructed: .01,.02,...,.30; .35,.40,...,.95; and .99. Existing calibrations were reused at the seven matching grid points; additional points used 500 independent reference paths. For observed Ĥ = .041653, the accepted candidate set is

$$
\{0.03,0.04,0.05,0.06\}.
$$

This is not the exact continuous interval \[0.03,0.06\], nor a validated confidence set for latent NIFTY volatility. The coverage property holds at tested grid values under clean fBm. The rejection of H=.1 is conditional on that observation model, which is not verified for range-based volatility proxies. Connecting calibration quantiles graphically does not establish calibration at intervening parameters. Confidence sets may be disconnected.

## 7. Stationary fOU simulation and population targets

### 7.1 Covariance and simulation

For stationary fOU (the fractional Langevin solution), the covariance is

$$
R_H(d)=\frac{\nu^2\Gamma(2H+1)\sin(\pi H)}{\pi}
\int_0^\infty\frac{\omega^{1-2H}\cos(\omega d)}{\alpha^2+\omega^2}d\omega.
$$

At zero lag $R_H(0)=\nu^2\Gamma(2H+1)/(2\alpha^{2H})$. Rescaling frequencies yields the normalized covariance

$$
\rho_H(d)=\frac{2\sin(\pi H)}{\pi}\int_0^\infty
\frac{u^{1-2H}\cos(\alpha d u)}{1+u^2}du.
$$

The estimator's affine invariance permits standardized zero-mean, unit-variance Gaussian simulations. For N observations at unit spacing, form the Toeplitz level covariance matrix $\Sigma_{ij}=\rho_H(|i-j|)$ and draw $X=LZ$ by Cholesky. Unlike fBm simulation, this directly samples stationary levels and requires neither cumulative sums nor burn-in. For H=.5, $\rho(d)=e^{-\alpha|d|}$, the classical OU correlation.

The integral was split at u=1 and evaluated by standard quadrature on \[0,1\] and cosine-weighted improper quadrature on \[1,infinity), with absolute tolerance $10^{-10}$ and warnings promoted to errors. All sixteen main covariance factorizations were independently checked. User-provided covariance validation at H=0.1, alpha=0.05, using 2,000 paths of 250 observations, showed near overlap across lags 0–20; exact fOU covariance-error table and mean/variance output were not supplied. Sampling is exact for the numerically evaluated Gaussian covariance, subject to quadrature and floating-point error.

### 7.2 Population structure functions and pseudo-true parameter

For the standardized stationary fOU process,

$$
v_H(d)=\operatorname{Var}(X_{t+d}-X_t)=2(1-\rho_H(d)),
\qquad E|X_{t+d}-X_t|^q=C_qv_H(d)^{q/2}.
$$

At small physical lags the variance has fractional scaling; at large lags it tends to twice the stationary variance. It need not approach that limit monotonically for all H.

For the fixed lag set $d=1,\ldots,L$ (or fixed observation spacing dt), with $x_d=\log d$, first-stage population slopes are

$$
\zeta^*(q)=\frac q2\,\frac{\sum_d(x_d-\bar x)\log v_H(d)}{\sum_d(x_d-\bar x)^2}.
$$

The second-stage estimator consequently has the population target

$$
\boxed{H^*(H,\alpha,L)=\frac{\sum_d(x_d-\bar x)\log v_H(d)}{2\sum_d(x_d-\bar x)^2}.}
$$

For fixed dt, lags and orders, stationary fOU covariance tends to zero (its integrable spectral density provides this through the Riemann–Lebesgue lemma). Fixed-lag increments likewise have covariance tending to zero. The same Gaussian moment and Cesàro argument as in Section 5 shows consistency of moments, and therefore $\widehat H_N\xrightarrow P H^*$. Unlike the ideal fBm model, H* need not equal H. Increasing length at a fixed temporal resolution does not remove finite-scale bias; an infill regime with decreasing physical lags is conceptually different and is not evaluated here.

Population moment-order proportionality is exact for this Gaussian model, even when the scaling relationship is curved across lags. In fact, any stationary centered Gaussian process with positive increment variances has this property for identical regression lag sets and weights. This reinforces the warning that linear scaling in q does not establish accurate latent-H inference.

The total bias decomposes into

$$
E[\widehat H_N]-H=\underbrace{E[\widehat H_N]-H^*}_{\text{finite-sample estimation bias}}+\underbrace{H^*-H}_{\text{finite-scale approximation bias}}.
$$

### 7.3 Population calculations (L=20, dt=1)

| alpha | H=.05 | .10 | .20 | .50 |
|---:|---:|---:|---:|---:|
|.001|.049982|.099958|.199876|.498308|
|.010|.049135|.098238|.196168|.483323|
|.050|.041184|.083171|.168459|.422002|
|.200|.016828|.036609|.083462|.260236|

The independent numerical calculation and user output agree to the displayed precision. Mean-reversion scale 1/alpha is 1000, 100, 20 and 5 observation intervals respectively. The key dimensionless quantity is alpha times physical lag, so alpha's numerical interpretation depends on the chosen time units.

## 8. fOU Monte Carlo results

### 8.1 Experimental design and bias decomposition

At N=1235, M=1000 per configuration, sixteen combinations of four H values and four alpha values were evaluated (16,000 trajectories). The existing fixed q and lag design was retained. There is no observation noise. RMSE is calculated both relative to H and relative to H*.

| H | alpha | H* | Mean Ĥ | Total bias | Scaling bias | Estimation bias | SD | RMSE(H) | RMSE(H*) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|.05|.001|.049982|.049897|-.000103|-.000018|-.000085|.008758|.008755|.008755|
|.05|.010|.049135|.049273|-.000727|-.000865|.000139|.009456|.009480|.009453|
|.05|.050|.041184|.041427|-.008573|-.008816|.000242|.008614|.012150|.008613|
|.05|.200|.016828|.016660|-.033340|-.033172|-.000167|.005740|.033830|.005739|
|.10|.001|.099958|.099412|-.000588|-.000042|-.000546|.013583|.013589|.013587|
|.10|.010|.098238|.097993|-.002007|-.001762|-.000245|.013381|.013524|.013377|
|.10|.050|.083171|.082604|-.017396|-.016829|-.000567|.012496|.021416|.012503|
|.10|.200|.036609|.036084|-.063916|-.063391|-.000525|.007561|.064361|.007575|
|.20|.001|.199876|.199482|-.000518|-.000124|-.000394|.019854|.019851|.019848|
|.20|.010|.196168|.195802|-.004198|-.003832|-.000366|.019435|.019873|.019428|
|.20|.050|.168459|.167446|-.032554|-.031541|-.001013|.018264|.037323|.018283|
|.20|.200|.083462|.083132|-.116868|-.116538|-.000330|.011282|.117411|.011282|
|.50|.001|.498308|.495028|-.004972|-.001692|-.003280|.027086|.027525|.027270|
|.50|.010|.483323|.481244|-.018756|-.016677|-.002079|.027429|.033217|.027494|
|.50|.050|.422002|.420515|-.079485|-.077998|-.001486|.026015|.083629|.026044|
|.50|.200|.260236|.257949|-.242051|-.239764|-.002287|.021115|.242969|.021228|

Rounded numbers may not add exactly. Monte Carlo means closely track the population target. Under strong mean reversion, finite-scale bias dominates. For H=.1 and alpha=.2, 99.2% of total bias magnitude is explained by scaling bias; RMSE relative to H is .064361 versus .007575 relative to H*. Stronger mean reversion can narrow the sampling distribution while moving it away from H. This illustrates precision around a misspecified target rather than a failure of numerical regression.

### 8.2 Stress test of clean-fBm confidence sets

The fOU simulations were independently evaluated using the previously calibrated clean-fBm acceptance regions at matching H and N. No additional calibration to fOU was performed.

| alpha | H=.05 | .10 | .20 | .50 |
|---:|---:|---:|---:|---:|
|.001|95.7|97.0|95.5|94.9|
|.010|94.0|97.0|94.6|91.3|
|.050|79.2|79.6|63.7|21.4|
|.200|0.5|0.0|0.0|0.0|

All entries are percent coverage for the true H. Weak mean reversion is reasonably compatible with the approximation. Strong mean reversion results in severe undercoverage, with no covered cases in 1,000 paths for three configurations. Zero observed coverage does not prove exactly zero population coverage. This failure is due to the wrong null sampling distribution rather than a defect in test inversion itself.

### 8.3 Scaling-range sensitivity

Population targets were computed for L=3,5,10,15,20,30,40. In every tested combination the population slope fell with maximum lag; reduction was much stronger at larger alpha. At H=.1, alpha=.2, approximate visual readings at L=3,5,10,20,40 are .082,.074,.057,.036609,.019. Only the L=20 figure is taken from the exact numerical table. Even the short-lag target need not equal H at fixed nonzero spacing. Shortening lags may reduce finite-scale bias but can alter sampling precision and noise sensitivity; no optimum is identified.

## 9. Implications for empirical roughness and changepoints

Notebook 01 gave an apparent Parkinson log-volatility estimate .041653 for NIFTY 50. Under ideal fBm, a true H=.1 has a central 95% sampling range [.073910,.129204]; clean-fBm test inversion rejects .1 at the specified grid. But stationary fOU with true H=.1 and alpha=.2 has a population target .036609 and mean .036084, of the same order as the NIFTY observation. This is a controlled counterexample to inferring latent H from a single apparent scaling exponent. It is not a calibration of NIFTY's H or alpha, nor proof that mean reversion explains the observed lag-sensitivity pattern.

A second counterexample from Notebook 01 uses independent centered Gaussian measurement error, $Y_t=\nu B_t^H+\epsilon_t$ with variance $\tau^2$. Its increment variance is $\nu^2 d^{2H}+2\tau^2$ and local effective exponent is $H\nu^2d^{2H}/(\nu^2d^{2H}+2\tau^2)$. Both models preserve moment-order proportionality while changing fitted roughness. The simple independent-noise model predicts increasing population effective slopes with lag, whereas the tested fOU population targets decrease with maximum lag. Distinct mechanisms can be investigated through scale-dependent patterns rather than a single number.

For changepoints, compare two stationary fOU regimes with fixed H=.1 but alpha=.01 versus .2: their population targets are .098238 and .036609, a difference of .061629. A rolling estimator could interpret that difference as changing roughness even when H is constant. This is a comparison of stationary regimes, not a simulation of a nonstationary transition, whose boundary effects and dependence must be handled separately. Likewise, at H=.05 short windows of 125 observations have RMSE .029761 even without contamination.

The next research question is whether genuine changes in latent H can be distinguished from changes in mean reversion, noise scale, other nuisance parameters, or sample-window effects. Candidate extensions include joint H-alpha estimation from the full fOU covariance or variogram, noise-aware moment fitting, alternative moment weighting using joint covariance, and simulation-calibrated changepoint tests. These are proposed methods, not established novel contributions.

## 10. Implementation, reproducibility and limitations

Python/NumPy/Pandas/SciPy/Matplotlib implementation: `fgn_autocovariance`, `fgn_covariance_matrix`, `fgn_cholesky`, `simulate_fbm`, Notebook 01 estimator functions, `estimate_hurst_batch`, `run_monte_carlo`, `summarize_monte_carlo`, `monte_carlo_acceptance_region`, `invert_monte_carlo_tests`, `fou_autocorrelation`, `fou_covariance_row`, `fou_cholesky`, `simulate_fou`, `population_hurst_fou`, and `run_fou_monte_carlo`. The main fBm study used SeedSequence(2027), sample-size extensions 2028, fine-grid calibrations 2029, and fOU main experiments 2032. Batched draws typically use 100 paths; configuration-specific seed streams and cached factors limit repeated computation. Record package versions, exact seeds, configuration grids, time units and numerical tolerances.

Notebook outputs are intended for outputs/monte_carlo/: sample_size_results.csv, sample_size_summary.csv, convergence_results.csv, coverage_results.csv, confidence_set_calibration.csv, fou_validation.csv, fou_population_targets.csv, fou_monte_carlo_results.csv, fou_summary.csv, fou_coverage.csv, and fou_scale_sensitivity.csv. Preserve these derived simulation outputs for subsequent notebooks.

The main experiments total 51,000 paths, excluding pilot, validation and extra calibration simulations. This report uses the supplied numerical tables and plots, and independently reproduced the fOU population targets. The executed notebook, raw simulation draws, exact versions and complete fOU validation error table were not available for a full independent replication. Convergence-rate and nonbaseline scaling-range values read from plots are labeled approximate. No empirical financial time series were refitted in this notebook.

The study addresses Gaussian fBm and stationary Gaussian fOU under specified grids only. Statistical efficiency relative to alternative estimators has not been established. Fixed-lag consistency does not imply robustness, asymptotic normality, or a particular convergence rate. Confidence sets are model dependent, and their validation does not carry over automatically to noisy range estimates. No fitting of the full price-volatility model, leverage, or latent volatility recovery has been conducted.

## 11. Conclusions and subsequent research

The estimator is mathematically consistent under clean fBm at fixed lags, numerically validated and nearly unbiased in the tested rough regime at N=1235. Sample size materially affects precision; empirical standard-deviation decay is close to root-N in much of the rough regime but slower in the highly persistent case. Monte Carlo test inversion produces calibrated model-conditional confidence sets under fBm. Under stationary fOU, finite-lag scaling instead targets H*, and approximation bias can dominate estimation error even without observational noise. Clean-fBm inference can then severely undercover the true latent parameter.

Notebook 03 should focus on distinguishing mean reversion, proxy noise, scaling ranges and weighting effects, then investigate candidate corrections. Notebook 04 should calibrate changepoint procedures to control spurious detections from nuisance-parameter changes and short-window sampling variability. Notebook 05 should revisit empirical comparisons with model-aware uncertainty.

## References

1. Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). Volatility is rough. *Quantitative Finance*, 18(6), 933–949. https://arxiv.org/abs/1410.3394
2. Cheridito, P., Kawaguchi, H., & Maejima, M. (2003). Fractional Ornstein–Uhlenbeck processes. *Electronic Journal of Probability*, 8, 1–14. https://doi.org/10.1214/EJP.v8-125
3. Hult, H. *Topics on fractional Brownian motion and regular variation for stochastic processes*. Doctoral thesis, KTH, Chapter 6 (fOU spectral covariance and parameter estimation). https://www.math.kth.se/matstat/fofu/reports/hultthesis.pdf
4. Cont, R., & Das, P. (2024). Rough volatility: Fact or artefact? *Sankhyā B*.
5. Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61–65.
