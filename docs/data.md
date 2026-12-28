# Data

For each country I used a public list of people still listed as missing in July 2025 and population figures from public agencies. People marked as found by then are not included. The lists are about real people, so please use them only for totals.

| Data | From | One row is | Rows |
|---|---|---|---|
| Missing people, U.S. | NamUs | a person | 25,630 |
| Missing people, Mexico | RNPDNO | a record | 129,830 |
| U.S. population, 1969 to 2022 | SEER | a county and year, by age, sex and race | 16,219,290 |
| U.S. population, 2023 and 2024 | Census Bureau | a county | 3,144 |
| Mexico's population by year | CONAPO | a state and year, by age and sex | 737,660 |
| Mexico's population in 2020 | INEGI | a state | 32 |
| Metro areas | Bureau of Labor Statistics | a county | 1,915 in the newest list |

## United States

**Missing people.** [NamUs](https://namus.nij.ojp.gov/) is the Justice Department's public database of missing people. I used the list of July 17, 2025, collected with [NightOwlRecon's script](https://github.com/NightOwlRecon/NamUs-Data). The list itself is not in this repository, because it names people. The tables made from it, without names, are in `export/`. NamUs [lists a person only if the police agree](https://namus.nij.ojp.gov/frequently-asked-questions), and says that it [was not designed for statistics](https://www.ojp.gov/pdffiles1/nij/310356.pdf). [Methods](methods.md#which-reports-are-counted) explains which reports the fit uses.

**Population.** The figures up to 2022 are from the National Cancer Institute's [SEER program](https://seer.cancer.gov/popdata/download.html). SEER now offers 1969 to 2024 instead, so use the file in this repository to get the same numbers. "Adjusted" in its name is about people who moved after [hurricanes Katrina and Rita](https://seer.cancer.gov/popdata/hurricane_adj.html), not about age. My script leaves out [some early populations](methods.md#which-reports-are-counted). For 2023 and 2024 I used the Census Bureau's [county estimates](https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/counties/totals/co-est2024-alldata.csv). Nearly all the county names come from [NBER's table](https://data.nber.org/census/population/cencounts/) of older censuses.

**Metro areas.** The Bureau of Labor Statistics lists [which counties form each metro area](https://www.bls.gov/cew/classifications/areas/county-msa-csa-crosswalk.htm), in versions from 2003, 2013 and 2023. It uses the 2013 version for 2013 to 2023 and the 2023 version after that. My script already switches in 2004 and 2013, which affects metro areas but not counties or states.

## Mexico

**Missing people.** The [RNPDNO](https://versionpublicarnpdno.segob.gob.mx/Dashboard/Index) is the national registry, run by Mexico's National Search Commission (CNB). I used [version 4](https://doi.org/10.6084/m9.figshare.28283000.v4) of a copy that Montserrat Mora collected on July 1, 2025, with the names removed. The registry lists people whether or not a crime is presumed ([General Law](https://www.diputados.gob.mx/LeyesBiblio/pdf/LGMDFP.pdf), article 4), and how many are still missing is [disputed](https://www.ksat.com/news/world/2026/03/27/mexico-says-a-third-of-130000-missing-people-might-be-alive-fueling-criticism-from-families/).

In 47,745 records (36.8%) all dates, sex, status and municipality are confidential. Only the state (in all but 585) and the agency that sent the record show. Families can ask for a person's details not to be made public (article 108 of the same law), but the file does not say why a record is confidential. The share runs from 9% in one state to 69% in another, so a chart of the visible records misses far more people in some than in others.

Some figure titles and file names here say "INEGI" for these records by mistake.

**Population.** The chart by year uses figures from [CONAPO](https://www.gob.mx/conapo/documentos/bases-de-datos-de-la-conciliacion-demografica-1950-a-2019-y-proyecciones-de-la-poblacion-de-mexico-2020-a-2070), the government's population council, which came with the same copy. The slope across states uses the [2020 census](https://www.inegi.org.mx/programas/ccpv/2020/), the only part here from INEGI, the statistics institute.

## Map outlines

The U.S. maps use the Census Bureau's [2024 outlines](https://www2.census.gov/geo/tiger/TIGER2024/). The two maps in `plots/mexico/` use [state outlines](https://github.com/jschleuss/mexican-states) made from OpenStreetMap, and need its credit wherever shown. The older U.S. outlines, 1900 to 2023, are from NHGIS. No result uses them, and [Running the code](running.md) shows how to skip them.

## Credits and terms

Terms were read on December 28, 2026.

| Source | Credit | May the files be passed on? |
|---|---|---|
| NamUs | NamUs, National Institute of Justice, Office of Justice Programs, U.S. Department of Justice | Its [policy](https://namus.nij.ojp.gov/reuse-policy) covers text and pictures, and does not mention the records |
| RNPDNO copy | Mora, Montserrat (2025). Missing and Unaccounted-for People in Mexico (1960s–2025). figshare. Dataset. https://doi.org/10.6084/m9.figshare.28283000.v4 | No license is given, so ask its author |
| SEER | Surveillance, Epidemiology, and End Results (SEER) Program Populations (1969-2022) (www.seer.cancer.gov/popdata), National Cancer Institute, DCCPS, Surveillance Research Program | No terms found |
| Census Bureau | U.S. Census Bureau | [Yes](https://www2.census.gov/geo/pdfs/maps-data/data/tiger/tgrshp2024/TGRSHP2024_TechDoc.pdf) |
| Metro areas | U.S. Bureau of Labor Statistics | [Yes](https://www.bls.gov/bls/linksite.htm) |
| County names | NBER | No terms found |
| CONAPO | CONAPO | [Yes](https://www.datos.gob.mx/dataset/proyecciones-de-poblacion), under CC BY 4.0 |
| INEGI | Fuente: INEGI, Censo de Población y Vivienda 2020 | [Yes](https://www.inegi.org.mx/contenidos/inegi/doc/terminos_info.pdf), if you say the analysis is not INEGI's |
| Mexican outlines | © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright) | Yes, under the same license |
| NHGIS | IPUMS NHGIS, University of Minnesota, www.nhgis.org | [Not without permission](https://www.nhgis.org/citation-and-use-nhgis-data) |
