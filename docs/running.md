# Running the code

These steps were tested on Linux with Python 3.13 in December 2026, not on Windows or a Mac. The repository holds 6 GB of data in Git LFS, so they fetch each part when it is needed.

## Get the text and figures

Install [Git LFS](https://git-lfs.com), then run:

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/asarkar17812/missing_persons
cd missing_persons
```

This downloads about 180 MB and leaves short placeholders where the large data files go. `git lfs pull` on its own would fetch everything, most of it old map outlines that no result uses, so always name the files you want, as below.

## Set up Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "pandas<3" matplotlib statsmodels geopandas missingno plotly kaleido openpyxl requests
```

`namus_cleaning.py` does not work with pandas 3.

## Repeat the U.S. result

```bash
git lfs pull --include="export/mp_term.csv,export/pop_term.csv"
MPLBACKEND=Agg python scripts/us/visualization/regressions_all_places.py
```

The data is 22 MB, and the script takes about ten seconds. Near the top, the line for `Counties` from 1969 to 2024 should have `Poisson 0.997 [0.947, 1.047]` and `neg. binomial 0.843 [0.758, 0.927]`, which [Methods](methods.md) explains. The script also redraws two figures in `plots/regressions/`.

A `KeyError`, or `not recognized as being in a supported file format` from the maps below, means the data is probably still a placeholder. Run the `git lfs pull` line again, or wait until next month if GitHub says the repository is over its LFS limit.

`bar_charts.py`, `pi_charts.py` and `regressions.py` (the first fit, since replaced) are in the same folder and run the same way. The maps need another 148 MB:

```bash
git lfs pull --include="source/shape files/2024"
MPLBACKEND=Agg python scripts/us/visualization/choropleth.py
```

## Run the Mexico scripts

These still have file paths from my own computers. Below, `sed` corrects the paths in a copy and passes it to Python, and the script itself stays as it is.

```bash
git lfs pull --include="source/mexico_missing_persons,export/poblacion.csv"
sed 's#/Users/.*/missing_persons/##; s#missing_persons/plots#plots#' scripts/mexico/regression.py | MPLBACKEND=Agg python -
```

This fetches 39 MB and redraws `plots/mexico/cumulative_scaling.png`. The slope is in the figure's legend, `1.113 [0.659, 1.567]`.

Two others draw sex and ages, and the chart by year (@lapanquecita's script). They have Windows paths, so their `sed` command is different, and the second one needs Chrome.

```bash
sed '/F:/s#\\#/#g; s#F:/.*missing persons/##' scripts/mexico/demographics.py | MPLBACKEND=Agg python -
sed '/F:/s#\\#/#g; s#F:/.*missing persons/##' scripts/mexico/scaling_per_100k.py | MPLBACKEND=Agg python -
```

You can ignore the warnings these scripts print. `git restore plots` brings back the original figures.

## What does not work yet

- **The notebook.** Please read `mp.ipynb` and do not run it. Its paths are old, and with those corrected, cell 10 (counting from 0) would overwrite the two tables that the U.S. result needs.
- **Rebuilding the tables.** The scripts in `scripts/us/data/cleaning/` have old paths too. `population_cleaning.py` stops with an error at the map file for 2010, and `namus_cleaning.py` needs the NamUs list, which [is not here](data.md#united-states). The finished tables are in `export/`.
- **Six other scripts.** `regression_ts.py`, `cumulative_timeSeries.py`, `cbsaType_distribution.py`, `population_pyramids.py`, `inegi.py` and `poblacion_cleaning.py` also have old paths and stop with a `FileNotFoundError`.
- **Most of the figures.** I made 59 of the 82 by changing dates or columns by hand, so no script draws them.
- **The scraper.** `namus.py` saves only at the very end, into an `output/` folder that you must make first. NamUs also keeps changing, so a new download will not match the list of July 17, 2025.
