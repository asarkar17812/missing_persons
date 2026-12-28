# Methods

I wrote the scripts for cleaning the data and for Mexico, except [`scaling_per_100k.py`](../scripts/mexico/scaling_per_100k.py), the chart by year, which is @lapanquecita's. In December 2026 Claude replaced my first U.S. fit with the one below, [`regressions_all_places.py`](../scripts/us/visualization/regressions_all_places.py).

## United States

### Which reports are counted

A report here is one person still listed as missing in NamUs on July 17, 2025, so people found before then are not counted. Each one counts in the county where the person was last seen and the year they disappeared.

| Step | Reports | Left out |
|---|---|---|
| On the list | 25,630 | |
| With a county in a state or Washington, D.C. | 25,532 | 98 |
| Dated 1969 to 2024 | 24,486 | 1,046 |
| Matched to that county's population that year, so in the fit | 23,674 | 812 |

Of the 812 without a match, 669 are in Alaska. For more than 550 this is because the population file, [SEER](data.md#united-states), gives [some counties only as a group](https://seer.cancer.gov/popdata/modifications.html) in early years, and my script [`population_cleaning.py`](../scripts/us/data/cleaning/population_cleaning.py) still removes those groups. They are all of Alaska before 1990, Hawaii before 2000, New York City before 1980 and a few others. Most of the rest are counties spelled differently in the two files.

### The model

For each place $u$, such as a county, the model expects this many reports from 1969 to 2024:

```math
E[y_u] = e^{\gamma} c_u N_u^{\beta}
```

- $y_u$ is the number of reports, which can be zero.
- $c_u$ is 1 for a place listed every year and less for the others.
- $N_u$ is its average population.
- $\gamma$ sets the general level.
- $\beta$ is the slope. At 1, the average rate is the same whatever the size, and below 1 it is lower in larger places.

Some places are listed for only part of that time, so each year $t$ gets a weight $r_t$, the matched reports divided by the whole table's population, both that year. $T_u$ is the years the place is listed, and $N_{ut}$ its population in year $t$.

```math
c_u = \frac{\sum_{t \in T_u} r_t}{\sum_{t=1969}^{2024} r_t} \qquad N_u = \frac{\sum_{t \in T_u} r_t N_{ut}}{\sum_{t \in T_u} r_t}
```

Every place in the population table is fitted by maximum likelihood, with $\ln c_u$ as the offset, in two models. Poisson takes the variance to equal the mean $\mu = E[y_u]$. The negative binomial takes it to be $\mu + \alpha\mu^2$ and fits $\alpha$ too (1.06 for counties), which gives small places more weight.

The count models' 95% confidence intervals are 1.96 robust (HC3) standard errors to each side. The negative binomial's use the observed second derivatives and keep $\alpha$ fixed. The least-squares fits, here and for Mexico, have ordinary $t$ intervals.

| Places | Number | With no reports | Poisson | Negative binomial |
|---|---|---|---|---|
| Counties | 3,158 | 1,000 | 0.997 (0.947 to 1.047) | 0.843 (0.758 to 0.927) |
| Counties outside Alaska | 3,123 | 981 | 1.021 (0.975 to 1.067) | 0.927 (0.852 to 1.002) |
| Counties of 10,000 people or more | 2,437 | 500 | 1.023 (0.977 to 1.069) | 0.965 (0.917 to 1.012) |

For all counties, the Poisson interval includes 1 and the negative binomial one stays below it. They differ because of the smallest counties, whose higher rate comes mostly from Alaska and [one county in Texas](#small-counties).

<details>
<summary>States and metro areas</summary>

| Places | Number | With no reports | Poisson | Negative binomial |
|---|---|---|---|---|
| States and D.C. | 51 | 0 | 0.978 (0.693 to 1.263) | 0.731 (0.207 to 1.255) |
| Groups of metro areas (CSAs) | 214 | 3 | 0.931 (0.808 to 1.054) | 1.064 (0.971 to 1.156) |
| Metro and small-town areas (CBSAs) | 1,039 | 137 | 0.943 (0.881 to 1.006) | 0.925 (0.841 to 1.010) |
| Metro areas (MSAs) | 415 | 10 | 0.942 (0.855 to 1.028) | 0.982 (0.863 to 1.101) |
| Small-town areas (MicroSAs) | 665 | 136 | 0.962 (0.622 to 1.303) | 0.757 (0.360 to 1.155) |

</details>

For states and for metro or small-town areas, the fits do not settle whether the slope differs from 1. The area fits also depend on [which list of areas](data.md#united-states) is used for which year.

### The first fit

[`regressions.py`](../scripts/us/visualization/regressions.py) fits a least-squares line through the logarithms of reports and population, with each county's population from its last row in `mp_term.csv`. Zero has no logarithm, so the 1,000 counties without reports drop out. The small ones that stay have at least one, so their rate looks too high and the slope comes out too low, at 0.665 (0.639 to 0.691).

The new script simulates the counties 200 times with a true slope of 1, the real populations and the same $\alpha$. The line then gives 0.67 on average and Poisson 1.00.

### Small counties

Here the counties are in seven groups by average population. A group's rate is $\sum y_u / \sum c_u N_u$, a total over the 56 years, with an interval from resampling its counties. The six groups with 10,000 people or more average 7.6 to 8.8 reports per 100,000, though single counties vary far more. The smallest counties average 17, from 664 reports.

That leaves out the 812 without a population. Claude placed those too, with estimates of the missing populations. The smallest counties then average about 26, from 1,018 reports, over half of them in Alaska, and the other groups 7.6 to 9.4. Outside Alaska the smallest average about 12, but 114 of those 478 people were last seen in Brooks County, Texas, wherever they lived. The other 691 counties average 9.4 (7.9 to 11.2).

With every report placed, the county slopes are 0.96 (Poisson) and 0.74 (negative binomial). Without Alaska and Brooks County they are 1.03 (0.98 to 1.07) and 0.96 (0.91 to 1.01).

The code for this is not in this repository, nor is that for three other checks by Claude: Mexico's count models, Mexico's 2025 populations, and the test of the confidence intervals.

## Mexico

The fit ([`regression.py`](../scripts/mexico/regression.py)) uses the 126,894 of 129,830 records in the national registry (RNPDNO) that name a state, of any year, confidential or not. I fitted a least-squares line to the 32 states (counting Mexico City):

```math
\log_{10} y_s = \gamma + \beta \log_{10} N_s
```

Here $y_s$ counts a state's records and $N_s$ its population in the 2020 census. The slope $\beta$ is 1.113 (0.659 to 1.567), $\gamma$ is −3.856 and R² is 0.455. The interval includes 1, so larger states may have more records for their size, or fewer. In checks by Claude, the count models give 0.89 (0.65 to 1.14) and 0.96 (0.63 to 1.29), and the line with projected populations for 2025 gives 1.12.

## What could be wrong

The fit cannot tell a county where nobody is missing from one where [nobody used NamUs](../README.md#limitations). People may also be found sooner in some places, which would change the rates in both countries. I have not checked it.

The Poisson intervals are a little too narrow. On the simulated counties, which vary more evenly than real ones, they held the true slope about nine times out of ten. Counties in one state share laws and agencies, so they may be alike, and clustering the errors by state widens the intervals to 0.936 to 1.058 (Poisson) and 0.683 to 1.002 (negative binomial). Both then include 1.
