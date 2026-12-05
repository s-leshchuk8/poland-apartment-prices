# Apartment asking prices in Poland

**January 2024 · 15,521 listings across 15 cities**

Solomiia Leshchuk · Maksym Kyba · Olena Kulyniak

## 1. Introduction and research questions

We examine how two location attributes relate to apartment asking prices per square metre in Poland. **Hypothesis 1** predicts a positive association with the number of nearby points of interest (POIs). **Hypothesis 2** asks whether mean log price per square metre differs between listings nearer to and farther from their city centre. We first estimate pooled associations, then examine how those patterns differ across cities.

## 2. Data and methodology

The source is Krzysztof Jamroz’s *Apartment Prices in Poland*, version 9. January contains 15,521 unique listing IDs and February contains 16,361. The snapshots share 9,192 IDs, equivalent to **56.18% of February** and **59.22% of January**. We retained the January snapshot to avoid counting the same IDs in both months. Listings within buildings or neighbourhoods can still be dependent, and separate IDs can describe the same property. The prices are asking prices. [Kaggle dataset](https://www.kaggle.com/datasets/krzysztofjamroz/apartment-prices-in-poland) · [Preparation and checks](01_data_preparation_eda.ipynb)

All January rows passed the checks for missing values, duplicate records and invalid numeric values. We use `price_per_m2` (asking price in PLN divided by floor area in m²), its natural logarithm `log_price_per_m2`, `poiCount` (POIs within 500 m), `centreDistance` (km) and `city`. All three notebooks use the same January listings. The OLS tests use a one-sided alternative and the Welch tests use a two-sided alternative, each at a nominal 5% level. Reported 95% intervals are two-sided. [Shared dataset](data/apartments_jan2024_clean.csv) · [Schema and reproduction](README.md)

## 3. Exploratory data analysis

| Variable | Mean | Median | Variance | SD | Min | Q1 | Q3 | IQR | Max | Skewness | Excess kurtosis | 95% CI for mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Price (PLN/m²) | 13,747.1142 | 13,158.5915 | 25,683,030.8908 | 5,067.8428 | 4,258.0951 | 9,905.6604 | 17,009.5578 | 7,103.8974 | 30,281.6901 | 0.532103 | −0.139959 | [13,667.3799, 13,826.8485] |
| Log price | 9.457908 | 9.484830 | 0.147511 | 0.384071 | 8.356577 | 9.200862 | 9.741531 | 0.540669 | 10.318299 | −0.288621 | −0.473669 | [9.451866, 9.463951] |
| POIs | 21.209200 | 14 | 638.566735 | 25.269878 | 0 | 7 | 25 | 18 | 212 | 2.908624 | 10.753182 | [20.811620, 21.606781] |
| Distance (km) | 4.248463 | 3.85 | 7.959868 | 2.821324 | 0.02 | 1.89 | 6.07 | 4.18 | 16.51 | 0.780343 | 0.343788 | [4.204074, 4.292852] |

Each row uses 15,521 observations. The intervals use the Student t distribution with the sample standard error and assume independent observations. Log-transforming price reduced absolute skewness from 0.532103 to 0.288621 and compressed the upper tail. Residual diagnostics remain necessary for models of log price. [Descriptive statistics](results/eda_descriptive_stats.csv) · [Price distributions](figures/01_price_distribution.png)

There were **770 listings with zero POIs (4.96%)** and **410 above 100 (2.64%)**. Median asking prices were 11,178.58 PLN/m² for zero POIs, 13,202.73 PLN/m² for 1–100, and 18,785.71 PLN/m² above 100. Both extreme groups remained in the analysis. The high right tail and the small number of listings at high POI counts warrant attention in the regression diagnostics. [POI and distance distributions](figures/02_poi_and_distance_dist.png)

Warsaw contributed **4,431 listings (28.55%, approximately 29%)**, compared with 2,315 (14.92%) for Kraków and 154 (0.99%) for Rzeszów. Warsaw’s median price was 17,123.29 PLN/m² and median distance was 5.63 km. Radom’s corresponding medians were 6,238.06 PLN/m² and 1.77 km. Median POI counts were 16 in Warsaw and 3.5 in Gdynia. Because prices and both predictors vary by city, city is a potential confounder. [City summary](results/eda_city_summary.csv) · [City price distributions](figures/03_prices_by_city.png)

Pooled Pearson correlations of log price with POI count and distance were 0.185765 and 0.122723. The corresponding Spearman correlations were 0.180240 and 0.096574. After subtracting city-specific means, the Pearson correlations were 0.211627 for POIs and −0.299840 for distance. The change of sign for distance motivates the city analysis in Section 5. [Correlation matrices](figures/04_correlation_matrix.png) · [Pooled scatterplots](figures/05_scatterplots.png)

## 4. Hypothesis 1. Amenities and apartment prices

For $x_i =$ `poiCount`, we fit $Y_i=\beta_0+\beta_1x_i+\varepsilon_i$ on the price and log-price scales. We test $H_0:\beta_1=0$ against $H_1:\beta_1>0$. The two models describe the same research question on different response scales. We computed scalar OLS and classical t inference, then verified the estimates against SciPy. [Amenities notebook](02_hypothesis_amenities.ipynb) · [OLS estimates](results/amenities_ols.csv) · [Fitted lines](figures/amenities_regressions.png)

| Response and fitted equation | Slope | Classical SE | t | One-sided p | 95% CI for slope | $R^2$ |
|---|---:|---:|---:|---:|---|---:|
| $\widehat{P}=12785.926666+45.319365x$ | 45.319365 | 1.568217 | 28.898651 | $3.27672\times10^{-179}$ | [42.245476, 48.393254] | 0.051066 |
| $\widehat{\ln P}=9.398026+0.002823400x$ | 0.002823400 | 0.000119881 | 23.551656 | $7.77953\times10^{-121}$ | [0.002588419, 0.003058381] | 0.034509 |

Both models use 15,521 observations and 15,519 residual degrees of freedom. The nominal tests favour positive pooled slopes. The price model estimates **45.32 PLN/m² per additional POI**. In the log model, the fitted geometric mean rises by **0.282739%** per additional POI, using $100(e^{\hat\beta_1}-1)$. The models explain about 5.11% and 3.45% of variation in their respective outcomes. These $R^2$ values refer to different response scales.

Changing residual spread in both models, especially on the log scale, calls constant variance into question. The few high-POI observations limit visual assessment of linearity at the upper end. Both Q–Q plots show tail departures, and listings may share building or neighbourhood characteristics. The reported standard errors, p-values and intervals therefore represent classical model-based inference. [Residuals versus fitted](figures/amenities_residuals.png) · [Residual Q–Q plots](figures/amenities_qq.png)

In the separate city fits on the PLN/m² scale, **8 slopes were positive and 7 negative**. The slopes ranged from **−25.03 PLN/m² per POI in Łódź** to **+81.27 in Gdynia**, compared with **+45.32** pooled. City-level $R^2$ ranged from 0.00000277 to 0.143488. These descriptive fits show heterogeneity across city markets and motivate adjustment for city and other location attributes. They also differ in sample size and POI range. [City estimates and pooled reference](results/amenities_city_ols.csv) · [City slopes](figures/amenities_city_slopes.png)

## 5. Hypothesis 2. Distance to the city centre and apartment prices

Let $Y=\ln P$, and let $\mu_{\mathrm{near}}$ and $\mu_{\mathrm{far}}$ be the respective means of $Y$. We test $H_0:\mu_{\mathrm{near}}=\mu_{\mathrm{far}}$ against $H_1:\mu_{\mathrm{near}}\ne\mu_{\mathrm{far}}$. With the global median of **3.85 km**, near means $d\le3.85$ km and far means $d>3.85$ km. We estimate near minus far.

| Group | n | Mean log price | Sample variance (log) | SD (log) | Geometric mean (PLN/m²) |
|---|---:|---:|---:|---:|---:|
| Near | 7,767 | 9.414713 | 0.195340 | 0.441973 | 12,267.55 |
| Far | 7,754 | 9.501176 | 0.095879 | 0.309643 | 13,375.45 |

Under sufficiently independent sampling and finite group variances, these sample sizes support a central limit approximation for the group means. Near-group log variance is about twice the far-group variance. Welch’s test uses the group-specific variances and Welch–Satterthwaite degrees of freedom. The intervals condition on the observed cutoffs and do not account for spatial clustering or uncertainty in the estimated median. [Group statistics](results/distance_group_statistics.csv) · [Group distributions](figures/distance_group_distributions.png)

| Comparison | n near / far | Difference (log) | SE | Welch t | df | Two-sided p | 95% CI (log) | Geometric difference and 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Median split | 7,767 / 7,754 | −0.086463 | 0.006125 | −14.116557 | 13,911.270437 | $6.13281\times10^{-45}$ | [−0.098469, −0.074458] | −8.2831% [−9.3776%, −7.1753%] |
| $d<2$ km vs. $d>6$ km | 4,092 / 3,992 | −0.107427 | 0.008502 | −12.635316 | 6,596.183539 | $3.53122\times10^{-36}$ | [−0.124094, −0.090760] | −10.1858% [−11.6703%, −8.6763%] |

Both Welch tests reject equality at the nominal 5% level. Exponentiating the log difference and subtracting 1 gives the relative difference in geometric means. The alternative cutoffs omit 7,437 listings (47.92%), so that row describes a more separated subset. Normal-reference checks produced $z=-14.116557$ and $-12.635316$, with two-sided p-values of $3.00311\times10^{-45}$ and $1.34851\times10^{-36}$ respectively. Their log-scale intervals were [−0.098468, −0.074459] and [−0.124091, −0.090763]. These checks reuse the same observations and assumptions. [Welch estimates](results/distance_welch_tests.csv) · [Normal-reference checks](results/distance_additional_tests.csv) · [Threshold comparison](figures/distance_robustness_comparison.png)

### City composition and Simpson-type reversal

Using each city’s own median, the near group was more expensive in **10 of 15 cities**, reversing the pooled direction in those ten. The city-specific contrasts ranged from **−8.58% in Szczecin** to **+25.32% in Kraków**. Local cutoffs can put the same distance into different categories across cities.

At the fixed 3.85 km cutoff, Warsaw made up **16.52% of near** and **40.60% of far** listings. Radom had 249 near listings and none in the far group. Restricting the pooled comparison to the 14 cities with both groups yields **−0.064864 log points (−6.28%)**. Applying common listing-share weights across those same cities and the same cutoff yields **+0.124762 log points (+13.29%)**. This sign reversal shows the role of city composition. The fixed-cutoff effects have mixed signs (10 positive, 4 negative), so the result is a Simpson-type reversal under standardization rather than a uniform reversal across all strata. [City estimates, group shares and weights](results/distance_city_analysis.csv) · [City-specific median contrasts](figures/distance_city_effects.png)

The descriptive pooled continuous-distance fit is $\widehat{\ln P}=9.386932+0.01670648d$, with $R^2=0.015061$. It corresponds to **+1.6847%** in fitted geometric price for 1 km. In city-specific fits, **10 of 15 slopes were negative**. For example, Kraków’s slope was **−0.054222 log points/km** ($R^2=0.291424$), and Warsaw’s was **−0.033786 log points/km** ($R^2=0.232791$). The residual plots show changing spread and tail departures, so these regressions serve as descriptive cross-checks. [Pooled regression](results/distance_pooled_regression.csv) · [City slopes](results/distance_city_analysis.csv) · [Regression diagnostics](figures/distance_pooled_regression.png) · [Detailed methods and checks](reports/hypothesis_distance.md)

## 6. Overall conclusions, limitations and future work

More POIs were associated with higher pooled asking prices on both response scales. The fitted per-POI change was small and POI count explained a limited share of price variation. For distance, the pooled median split showed an 8.28% geometric difference, with lower prices in the near group. The sign flipped after balancing the city composition on common support. Both analyses show why small p-values alone offer limited guidance on practical importance or local market patterns.

The study is observational and covers one month of asking prices on a listing platform. Selection, repeat properties under separate IDs, spatial dependence, apartment condition, floor area, building characteristics and neighbourhood quality can affect the estimates or their uncertainty. City adjustment addresses one source of composition differences. It leaves other differences and possible city-specific relationships in place. The data support associations and offer no identified causal price effects.

Future work could model POIs and continuous distance jointly, include apartment and building covariates, and allow nonlinear effects or city-specific slopes. Geographically clustered or spatially informed uncertainty estimates would address dependence more directly. Additional months with property-level deduplication and matched transaction data would help evaluate stability and differences between asking and sale prices.
