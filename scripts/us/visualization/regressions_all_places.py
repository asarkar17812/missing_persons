"""
Scaling of U.S. NamUs cases vs. population, with zero-case places kept in.

regressions.py fits  log10(cases_u) = gamma + beta * log10(pop_u)  by OLS.
log10(0) is undefined, so every place with no cases is dropped before the fit.
Over 1969-2024 that removes 1,000 of 3,158 counties, nearly all of them small.
The small counties that stay are the ones that happened to have a case, so
their rate looks higher than it is and beta comes out too low.

This script fits the counts themselves, so a zero is an ordinary data point:
    E[cases_u] = exp(gamma) * coverage_u * pop_u ** beta
beta means the same thing as in regressions.py. coverage_u allows for places
that are listed for only part of the window: metro areas are created, retired
and renumbered, so are a few counties, and the population panel starts in 1990
for Alaska and 2000 for Hawaii. coverage is 1 for a place listed in every year.
Two count models are fitted:

    - Poisson. Follows the total number of cases, so large places carry most of
      the weight.
    - Negative binomial. Allows places of the same size to differ by more than
      chance, which gives small places more weight than Poisson does.

Both get robust (HC3) 95% intervals, which allow for more spread than the model
expects and for a few very large places.

Six things are printed, in this order:

    1. beta at the six levels of regressions.py for three windows: the OLS fit
       as published, then both count models with every place kept.
    2. The two count models on counties again: with counties in the same state
       allowed to be related, without Alaska, and with 10,000 people or more.
    3. A test of both methods on simulated counts whose true beta is 1.
    4. Cases per 100,000 people by county size.
    5. beta year by year, averaged by decade, for all six levels, with the share
       of places that have no cases, and the national rate in a few years.
    6. A test of whether the yearly OLS beta rises by itself as cases grow.

Output:
    plots/regressions/cumulative/[1969-2024]county_rates_by_size.png
    plots/regressions/temporal/counties/[1969-2024]/[1969-2024]_beta_all_places_counties_annual.png

Run from the repository root (takes well under a minute):
    python scripts/us/visualization/regressions_all_places.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.optimize import minimize_scalar


# ---------------------------------------------------------------------------
# Load the cases and the population panel. For each year the panel lists every
# place that existed, with or without cases, which is where the zeros come from.
# State names are upper case in one file only, so both are upper-cased.
# ---------------------------------------------------------------------------
df_cases = pd.read_csv(r'export/mp_term.csv', dtype={'FIPS': str}, low_memory=False)
df_pop = pd.read_csv(r'export/pop_term.csv', dtype={'FIPS': str}, low_memory=False)

df_cases['DisappearanceDate'] = pd.to_datetime(df_cases['DisappearanceDate'])
df_cases = df_cases[
    (df_cases['DisappearanceDate'] > pd.to_datetime('1968-12-31')) &
    (df_cases['DisappearanceDate'] < pd.to_datetime('2025-01-01'))
].copy()
df_cases['Year'] = df_cases['DisappearanceDate'].dt.year

for df in (df_cases, df_pop):
    df['FIPS'] = df['FIPS'].str.zfill(5)
    df['State'] = df['State'].str.upper()

# Level -> (column that names the place, its population, CBSA type to keep).
LEVELS = {
    'States': ('State', 'State_pop', None),
    'Counties': ('FIPS', 'County_pop', None),
    'CSAs': ('CSA Code', 'CSA_pop', None),
    'CBSAs': ('MSA Code', 'MSA_pop', None),
    'MSAs': ('MSA Code', 'MSA_pop', 'MSA'),
    'MicroSAs': ('MSA Code', 'MSA_pop', 'MicroSA'),
}
WINDOWS = [(1969, 2024), (2000, 2024), (2010, 2024)]

# National cases per person in each year, used for coverage below.
national_pop = df_pop.drop_duplicates(['FIPS', 'Year']).groupby('Year')['County_pop'].sum()
national_rate = df_cases.groupby('Year').size() / national_pop


# ---------------------------------------------------------------------------
# The three fits. Each returns beta and its 95% confidence interval.
# ---------------------------------------------------------------------------
def robust_interval(model, alpha=0.0, groups=None):
    """
    95% interval for beta from how far the counts fall from the fit. Without
    groups this is HC3: each place's miss is scaled up by its pull on the line.
    With groups (states), misses in the same group are added up first, so places
    in one state may be related. Done by hand because statsmodels has no HC3 for
    count models and returns HC0 when asked for HC1.
    """
    X, y, mu = model.model.exog, model.model.endog, model.fittedvalues
    miss = (y - mu) / (1 + alpha * mu)
    weight = mu * (1 + alpha * y) / (1 + alpha * mu) ** 2
    bread = np.linalg.inv((X * weight[:, None]).T @ X)
    if groups is None:
        pull = weight * np.einsum('ij,jk,ik->i', X, bread, X)
        score = X * (miss / (1 - pull))[:, None]
    else:
        score = pd.DataFrame(X * miss[:, None]).groupby(np.asarray(groups)).sum().to_numpy()
        score = score * np.sqrt(len(score) / (len(score) - 1))
    se = np.sqrt((bread @ score.T @ score @ bread)[1, 1])
    return model.params[1] - 1.96 * se, model.params[1] + 1.96 * se


def fit_ols(cases, pop):
    """The fit in regressions.py: OLS on log10, zero-case places dropped."""
    cases, pop = np.asarray(cases, float), np.asarray(pop, float)
    keep = (cases > 0) & (pop > 0)
    model = sm.OLS(np.log10(cases[keep]), sm.add_constant(np.log10(pop[keep]))).fit()
    return (model.params[1], *model.conf_int()[1])


def fit_poisson(df, groups=None):
    """Poisson regression on every place."""
    X = sm.add_constant(np.log(df['pop'].to_numpy(float)))
    model = sm.GLM(df['cases'].to_numpy(float), X, family=sm.families.Poisson(),
                   offset=np.log(df['coverage'].to_numpy(float))).fit()
    return (model.params[1], *robust_interval(model, groups=groups))


def fit_negbin(df, groups=None):
    """
    Negative binomial regression on every place: variance = mu + alpha * mu^2.
    alpha is the value with the highest likelihood. Also returns alpha.
    """
    X = sm.add_constant(np.log(df['pop'].to_numpy(float)))

    def model(log_alpha):
        return sm.GLM(df['cases'].to_numpy(float), X, offset=np.log(df['coverage'].to_numpy(float)),
                      family=sm.families.NegativeBinomial(alpha=np.exp(log_alpha)))

    best = minimize_scalar(lambda a: -model(a).fit().llf, bounds=(-6, 3), method='bounded').x
    fit = model(best).fit()
    return (fit.params[1], *robust_interval(fit, np.exp(best), groups), np.exp(best))


# ---------------------------------------------------------------------------
# Build (cases, population) for one level and window, two ways.
# ---------------------------------------------------------------------------
def places_with_cases(level, start, end):
    """
    As in regressions.py: only places on the case list, last population listed.
    41 CBSAs switch between MSA and MicroSA. Here all their cases go under one
    type; all_places() splits them by the type in the year of the case.
    """
    key, pop_col, cbsa_type = LEVELS[level]
    cases = df_cases[df_cases['Year'].between(start, end)]
    df = cases.groupby(key).agg(
        cases=('CaseID', 'count'), pop=(pop_col, 'last'), cbsa_type=('CBSA Type', 'last'))
    if cbsa_type:
        df = df[df['cbsa_type'] == cbsa_type]
    return df.dropna(subset=['pop'])


def all_places(level, start, end):
    """
    Every place in the population panel, zeros kept. Years are weighted by the
    national rate, since recent years have many more cases than early ones.
    coverage is the weight of the years the place exists, so that a place created
    in 2013 is not mistaken for one that had no cases for 44 years. pop is its
    average population over those years, with the same weights. That makes
    pop * coverage proportional to the cases a place would have at the national
    rate.
    """
    key, pop_col, cbsa_type = LEVELS[level]
    cases = df_cases[df_cases['Year'].between(start, end)]
    pop = df_pop[df_pop['Year'].between(start, end)]
    if cbsa_type:
        cases = cases[cases['CBSA Type'] == cbsa_type]
        pop = pop[pop['CBSA Type'] == cbsa_type]
    # One row per place and year, so each year counts once.
    pop = pop.dropna(subset=[key]).drop_duplicates([key, 'Year'])
    share = pop['Year'].map(national_rate / national_rate.loc[start:end].sum())
    coverage = share.groupby(pop[key]).sum()
    df = pd.DataFrame({'pop': (share * pop[pop_col]).groupby(pop[key]).sum() / coverage,
                       'coverage': coverage})
    df = df.join(cases.groupby(key).size().rename('cases')).fillna({'cases': 0})
    return df[df['pop'] > 0]


def show(fit):
    return f"{fit[0]:.3f} [{fit[1]:.3f}, {fit[2]:.3f}]"


# ---------------------------------------------------------------------------
# 1. beta at every level and window: published fit, then the count models.
# ---------------------------------------------------------------------------
print("1. beta [95% CI] by window and level")
for start, end in WINDOWS:
    for level in LEVELS:
        old, new = places_with_cases(level, start, end), all_places(level, start, end)
        print(f"   {start}-{end}  {level:<9} zero cases: {(new['cases'] == 0).sum():>5,} of {len(new):>5,}"
              f"  | part of the window only: {(new['coverage'] < 0.9999).sum():>3,}"
              f"  | OLS, zeros dropped {show(fit_ols(old['cases'], old['pop']))}"
              f"  | Poisson {show(fit_poisson(new))}  | neg. binomial {show(fit_negbin(new))}")

# ---------------------------------------------------------------------------
# 2. The two count models disagree on all counties because they weigh the
#    smallest ones differently. How much hangs on those, on Alaska, and on
#    treating counties in the same state as unrelated? The first two digits of
#    a FIPS code are the state; 02 is Alaska.
# ---------------------------------------------------------------------------
counties = all_places('Counties', 1969, 2024)
state = counties.index.str[:2]
larger = counties[counties['pop'] >= 10_000]
print("\n2. Counties, 1969-2024")
for name, df, groups in (
        ("all, as above", counties, None),
        ("all, counties in a state may be related", counties, state),
        ("without Alaska", counties[state != '02'], None),
        ("10,000 people or more", larger, None),
        ("10,000 or more, counties in a state may be related", larger, larger.index.str[:2])):
    print(f"   {name:<51} {len(df):>5,} counties, {df['cases'].sum() / counties['cases'].sum():>4.0%} of cases"
          f"  | Poisson {show(fit_poisson(df, groups))}  | neg. binomial {show(fit_negbin(df, groups))}")

# ---------------------------------------------------------------------------
# 3. Which method recovers a beta of 1? Simulate counts in which cases are
#    proportional to population, with the spread between counties that the
#    negative binomial found, and fit them both ways. The real counts are fitted
#    by OLS on the same average populations, so the two can be compared.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(1)
alpha = fit_negbin(counties)[3]
exposure = counties['pop'] * counties['coverage']  # cases at the national rate, up to a constant
expected = (counties['cases'].sum() * exposure / exposure.sum()).to_numpy()
simulated = []
for _ in range(200):
    fake = counties.assign(cases=rng.poisson(expected * rng.gamma(1 / alpha, alpha, len(expected))))
    simulated.append((fit_ols(fake['cases'], fake['pop'])[0], fit_poisson(fake)[0]))
print("\n3. Counties simulated with a true beta of 1 (200 runs)")
for name, values in zip(('OLS, zeros dropped', 'Poisson, all places'), np.transpose(simulated)):
    print(f"   {name:<20} mean {values.mean():.2f}, middle 95% "
          f"{np.percentile(values, 2.5):.2f} to {np.percentile(values, 97.5):.2f}")
print(f"   Real counts, OLS on the same populations: {show(fit_ols(counties['cases'], counties['pop']))}")

# ---------------------------------------------------------------------------
# 4. Cases per 100,000 people by county size, with 95% intervals from
#    resampling the counties in each group (4,000 draws).
# ---------------------------------------------------------------------------
def rate_with_interval(df, draws=4000):
    cases, people = df['cases'].to_numpy(), (df['pop'] * df['coverage']).to_numpy()
    pick = rng.integers(0, len(df), (draws, len(df)))
    rates = 1e5 * cases[pick].sum(axis=1) / people[pick].sum(axis=1)
    return (1e5 * cases.sum() / people.sum(), *np.percentile(rates, [2.5, 97.5]))


edges = [0, 1e4, 2.5e4, 5e4, 1e5, 2.5e5, 1e6, np.inf]
sizes = ['under 10k', '10k to 25k', '25k to 50k', '50k to 100k', '100k to 250k', '250k to 1M', 'over 1M']
counties['size'] = pd.cut(counties['pop'], edges, labels=sizes, right=False)

rows = []
for size, df in counties.groupby('size', observed=True):
    rows.append((size, len(df), (df['cases'] == 0).sum(), int(df['cases'].sum()),
                 *rate_with_interval(df), *rate_with_interval(df[df['cases'] > 0])))
rates = pd.DataFrame(rows, columns=['size', 'counties', 'zero cases', 'cases', 'rate', 'low', 'high',
                                    'rate, zeros dropped', 'low ', 'high '])
print("\n4. Cases per 100,000 people by county size, 1969-2024 "
      f"(whole country, yearly rates added up: {1e5 * national_rate.sum():.1f})")
print(rates.round(1).to_string(index=False))
small = counties[counties['pop'] < 10_000]
alaska = small.index.str[:2] == '02'
print(f"   under 10k: Alaska has {alaska.sum()} of these counties and {int(small['cases'][alaska].sum())} of the "
      "cases; without Alaska the rate is {:.1f} [{:.1f}, {:.1f}]".format(*rate_with_interval(small[~alaska])))

# ---------------------------------------------------------------------------
# 5. beta year by year at every level, the published way and with Poisson.
# ---------------------------------------------------------------------------
rows = []
for level, (key, pop_col, cbsa_type) in LEVELS.items():
    for year in range(1969, 2025):
        df = all_places(level, year, year)
        rows.append((level, year, (df['cases'] == 0).mean(),
                     *fit_ols(df['cases'], df['pop']), *fit_poisson(df)))
annual = pd.DataFrame(rows, columns=['level', 'year', 'share with zero cases', 'OLS', 'ols_low', 'ols_high',
                                     'Poisson', 'poisson_low', 'poisson_high'])
annual['decade'] = (annual['year'] // 10 * 10).astype(str) + 's'
print("\n5. beta fitted on each year's cases, averaged by decade (1960s is 1969 only)")
print(annual.pivot_table(index='decade', columns='level', sort=False,
                         values=['OLS', 'Poisson', 'share with zero cases']).round(2).to_string())
no_alaska = pd.Series({year: fit_poisson(all_places('States', year, year).drop('ALASKA', errors='ignore'))[0]
                       for year in range(1969, 2025)})
print("   States without Alaska, whose population is listed from 1990, Poisson: "
      + ", ".join(f"{decade}s {beta:.2f}" for decade, beta in no_alaska.groupby(no_alaska.index // 10 * 10).mean().items()))
one = annual[annual['level'] == 'Counties']
print(f"   counties, single years: OLS {one['OLS'].min():.2f} to {one['OLS'].max():.2f}, "
      f"Poisson {one['Poisson'].min():.2f} to {one['Poisson'].max():.2f}")
print("   national cases per 100,000 people in one year: "
      + ", ".join(f"{year}: {1e5 * national_rate[year]:.2f}" for year in (1970, 2000, 2006, 2015, 2024)))

# ---------------------------------------------------------------------------
# 6. Would the yearly OLS beta rise even if nothing changed but the number of
#    cases? Give every place a fixed share of the cases (its 1969-2024 share),
#    deal out each year's real total by those shares, and fit OLS each year.
# ---------------------------------------------------------------------------
rows = []
for level in ('States', 'Counties'):
    share = all_places(level, 1969, 2024)['cases']
    for year in range(1969, 2025):
        df = all_places(level, year, year)
        fixed = share.reindex(df.index).fillna(0)
        draws = rng.multinomial(int(df['cases'].sum()), fixed / fixed.sum(), size=20)
        rows.append((level, f"{year // 10 * 10}s", fit_ols(df['cases'], df['pop'])[0],
                     np.mean([fit_ols(draw, df['pop'])[0] for draw in draws])))
fixed_share = pd.DataFrame(rows, columns=['level', 'decade', 'OLS, real cases', 'OLS, fixed shares'])
print("\n6. Yearly OLS beta by decade: real cases, and simulated cases with fixed shares")
print(fixed_share.pivot_table(index='decade', columns='level', sort=False).round(2).to_string())

# ---------------------------------------------------------------------------
# Figures. Same two colours in both: red for the published method (zeros
# dropped), blue for every county kept.
# ---------------------------------------------------------------------------
RED, BLUE = '#C0504D', '#1F4E79'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
x = np.arange(len(rates))
ax.errorbar(x - 0.12, rates['rate, zeros dropped'],
            yerr=[rates['rate, zeros dropped'] - rates['low '], rates['high '] - rates['rate, zeros dropped']],
            fmt='o', color=RED, mfc='white', ms=7, mew=1.6, lw=1.3, label='Only counties with a case')
ax.errorbar(x + 0.12, rates['rate'], yerr=[rates['rate'] - rates['low'], rates['high'] - rates['rate']],
            fmt='s', color=BLUE, ms=6.5, lw=1.3, label='All counties')
ax.set_yscale('log')
ax.set_yticks([5, 10, 20, 50], ['5', '10', '20', '50'])
ax.minorticks_off()
ax.set_ylim(4.5, 80)
ax.set_xticks(x, [f"{r['size']}\n{r['zero cases']:,} of {r['counties']:,}" for _, r in rates.iterrows()], fontsize=9.5)
ax.grid(axis='y', color='#E4E4E4', lw=0.7)
ax.set_axisbelow(True)
ax.set_xlabel('People in the county, and how many of those counties have no cases')
ax.set_ylabel('NamUs cases per 100,000 people [1969-2024]')
ax.set_title('Dropping counties with no cases raises the rate in small ones', loc='left')
ax.legend(frameon=False, loc='upper right')
fig.savefig(r'plots/regressions/cumulative/[1969-2024]county_rates_by_size.png', dpi=200)

fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
df = annual[annual['level'] == 'Counties']
ax.axhline(1, color='#6B6B6B', lw=1, ls='--')
ax.fill_between(df['year'], df['poisson_low'], df['poisson_high'], color=BLUE, alpha=0.18, lw=0)
ax.plot(df['year'], df['Poisson'], color=BLUE, marker='s', ms=4, lw=1.4, label='All counties (Poisson)')
ax.fill_between(df['year'], df['ols_low'], df['ols_high'], color=RED, alpha=0.18, lw=0)
ax.plot(df['year'], df['OLS'], color=RED, marker='o', mfc='white', ms=4.5, lw=1.4,
        label='Only counties with a case (OLS on logs)')
ax.set_xlim(1968, 2025)
ax.grid(axis='y', color='#E4E4E4', lw=0.7)
ax.set_axisbelow(True)
ax.set_xlabel('Year of the cases')
ax.set_ylabel('Scaling exponent β, counties')
ax.set_title("With every county kept, each year's β stays near 1", loc='left')
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0, 0.6))
fig.savefig(r'plots/regressions/temporal/counties/[1969-2024]/[1969-2024]_beta_all_places_counties_annual.png', dpi=200)

plt.show()
