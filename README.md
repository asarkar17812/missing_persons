# Missing Persons

Ayush Sarkar, 2025, with the Dynamical Systems Lab at NYU

This project is an attempt to understand how the rate of missing persons varies with population in different countries. I used public records from the United States and Mexico of people still listed as missing in July 2025.

On average, small and large U.S. counties have about the same rate of people listed as missing. The smallest have a higher one, mostly because of Alaska and one county in Texas. For Mexico's states, the data cannot settle whether the rate changes with size.

![People listed as missing per 100,000, by county size. With every county, the smallest group has 17 and the others 7.6 to 8.8. Without counties that have none, the smallest has 47.](plots/regressions/cumulative/%5B1969-2024%5Dcounty_rates_by_size.png)

*People listed as missing per 100,000, by county size, 1969 to 2024 in total. Blue squares count every county. Red circles drop counties with none, so small ones look too high. The first square, 17, is too low, because 812 people, mostly in Alaska, match no population figure. The scale is logarithmic, and the lines are 95% intervals.*

## Background

This project was born out of an interest in how the number of missing people has changed in Mexico, which faces one of the biggest missing persons crises globally. There seem to be few public databases of missing people, perhaps because the records are so sensitive. Of the Latin American countries I considered, Mexico's administrative divisions were the most complete and the most similar to those of the United States, although Colombia did seem promising.

## What I did

For U.S. counties, metro areas and states, and Mexico's states, I compared the number of people last seen there with the number who live there. The [lists](docs/data.md) are NamUs, the Justice Department's public database, and a copy of Mexico's national registry.

## Results

Grouped by size, U.S. counties of at least 10,000 people average 8 or 9 people listed as missing per 100,000, from 1969 to 2024 in total, though single counties vary widely. Smaller ones average about 26 once the 812 people above are [added with estimated populations](docs/methods.md#small-counties), about 12 without Alaska, and about 9 without one county in Texas as well. The code for these three is not here.

The slope says how the number of people listed grows with population. At 1 the average rate stays the same, and below 1 it is lower in larger counties. A Poisson regression gives 0.997. A negative binomial one gives small counties more weight, and its 0.843 (95% confidence interval 0.758 to 0.927) is [probably](docs/methods.md#what-could-be-wrong) below 1. Both leave out the 812 people and are lower [with them](docs/methods.md#small-counties).

For Mexico's 32 states the slope is 1.113, but its interval runs from 0.659 to 1.567, so larger states may have more records for their size, or fewer. The [years](docs/results.md#mexico-by-year) cannot be compared fairly, because 47,745 of the 129,830 records are confidential and hide the date, and people already found, alive or dead, are not in the file.

## Limitations

Both lists have only people somebody reported, so they cannot say how many go missing. In Mexico, migrants without papers generally do not report a missing relative, because they fear being deported or do not know how ([United Nations, 2022](https://digitallibrary.un.org/record/4032522/files/CED_C_MEX_VR_1_%28Recommendations%29-EN.pdf)). NamUs [does not have everyone](https://namus.nij.ojp.gov/frequently-asked-questions), and in December 2026 only [17 states](https://nij.ojp.gov/namus) required police to use it, so a county with nobody listed may still have missing people. The two countries cannot be compared here, because their registries follow different rules.

## How to run it

With [Git LFS](https://git-lfs.com) installed, this downloads about 200 MB, 22 MB of it data, instead of all 6 GB:

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/asarkar17812/missing_persons
cd missing_persons
git lfs pull --include="export/mp_term.csv,export/pop_term.csv"
python3 -m venv .venv
source .venv/bin/activate
pip install "pandas<3" matplotlib statsmodels
MPLBACKEND=Agg python scripts/us/visualization/regressions_all_places.py
```

This prints the slopes and redraws the figure. [Running the code](docs/running.md) covers the rest.

## In the repository

| Path | Contents |
|---|---|
| `scripts/` | The code |
| `source/`, `export/` | The original data, except the [U.S. list](docs/data.md#united-states), and the tables made from it |
| `plots/` | 82 figures, [most not to be used](docs/results.md#the-other-figures) |
| `mp.ipynb` | The notebook, [not to be run](docs/running.md#what-does-not-work-yet) |
| `mp_figures.pdf` | February 2026 slides, whose U.S. fit was replaced |

## Credits

I wrote the data cleaning, the Mexico analysis, and the first U.S. fit and its figures. Claude (Anthropic's AI) wrote the earlier README from my notes and notebooks. In December 2026 it refitted the U.S. numbers, so the U.S. results and figure here come from its code. It also wrote this README and `docs/`, and corrected notes in the notebook and scripts.

The U.S. list was collected with NightOwlRecon's script. Montserrat Mora collected the copy of Mexico's registry, which came with a chart and script by @lapanquecita.
