# Figures

These figures show how U.S. reports change with county size, year by year, and Mexico's records by year and by state. The main one, reports by county size, is in the [README](../README.md). Many titles say "cases" for what I call reports (U.S.) and records (Mexico), each someone listed as missing in July 2025.

## U.S. counties, year by year

![Line chart of the slope for U.S. counties, 1969 to 2024. The blue line, with every county kept, stays around 1, between 0.90 and 1.19. The red line, with only counties that have a report, climbs from about 0 to 0.31.](../plots/regressions/temporal/counties/%5B1969-2024%5D/%5B1969-2024%5D_beta_all_places_counties_annual.png)

At a slope (β) of 1, small and large counties have the same rate on average. The blue line keeps every county, and its shaded 95% confidence interval includes 1 in 50 of the 56 years, but not in 2024 (1.04 to 1.31). The slope does not show how many people went missing each year. The red line, my first method ("OLS on logs"), is too low because it leaves out every county without a report that year. It climbs mostly because it leaves out fewer counties in later years. Claude drew this figure in December 2026.

## Mexico, by year

![Bar chart of people on Mexico's registry whose records are not confidential, per 100,000 inhabitants, by year of disappearance. It goes from 0.16 in 2006 to 3.08 in 2010, stays between 2.63 and 4.82 until 2023, and is 5.89 in 2024 and 3.56 in 2025.](../plots/mexico/0.png)

This chart, signed @lapanquecita, came with the data. It shows people on the registry on July 1, 2025 whose records are not confidential, by year of disappearance, and the bar for 2025 stops in June. The bars cannot say how disappearances changed, because a low bar may be hidden records, people already found are not in the file, and there has been less time to find those who disappeared recently.

## Mexico, by state

![Scatter plot of 32 dots, for Mexico's states and Mexico City, with population across and records up, both on logarithmic scales. The dots rise to the right but scatter widely around the fitted line.](../plots/mexico/cumulative_scaling.png)

Each dot is a state or Mexico City, with its 2020 population and all its records, confidential ones included. The dots are so scattered that the slope, 1.113, [does not settle](methods.md#mexico) whether larger states have more records for their size. Nothing here shows why some states are far from the line. This title and some others say "INEGI" [by mistake](data.md#mexico).

## What the figures leave out

The U.S. figures leave out the [812 reports without a population](methods.md#which-reports-are-counted), mostly in Alaska. Mexico's chart by year leaves out 47,745 confidential records, 3,285 without a date and 1,551 from before 2006, and puts 4,894 people in the year of their report, the only date known. The chart by state leaves out 2,936 records that name no state.

## The other figures

There are 82 figures in [`plots/`](../plots), and most U.S. ones come in three versions, from 1969, 2000 or 2010 to 2024. These can be used:

| In `plots/` | Shows | Keep in mind |
|---|---|---|
| `demographics/`, sex (3) | 62.5% of the people listed in the U.S. since 1969 are male | |
| `demographics/`, ethnicity (3) | U.S. reports by group | "Other" hides Indigenous and Asian people |
| `type_distribution/` (3) | Since 1969, metro areas had 81% of U.S. reports and 83% of the population | |
| `regressions/temporal/counties/`, cumulative (3) | Running total of U.S. reports | It can only go up |
| `mexico/`, sex and age (2) | 76% are male where sex is known. Of 47,847 with a known age, 14,666 were 20 to 29 | The chart shows 48.1%, because it counts confidential records |
| `mexico/state_population_choropleth.png` | Population by state in 2020 | The title says 2025 |

Please do not use these:

| In `plots/` | Shows | Why not |
|---|---|---|
| `regressions/cumulative/`, regressions (4) | My first U.S. fit | It dropped places without reports, unlike the [new fit](methods.md#the-model) |
| `regressions/temporal/`, the rest (48) | The first fit by year | The same. For counties, see the first figure |
| `demographics/`, maps (6) | Number of U.S. reports by place | They mostly show where people live |
| `population_pyramids/` (3) | Age and sex, U.S. | They show age now, not at disappearance |
| `mexico/cases_choropleth.png` | Filled-in fields by state | A record can count five times |
| `mexico/missingValue_correlation_matrix.png` | Fields unknown together | Confidential fields count as filled in |

The slides of February 2026, [`mp_figures.pdf`](../mp_figures.pdf), still have the first U.S. fit and the maps.
