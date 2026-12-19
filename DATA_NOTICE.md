# Data notice

The MIT licence in [LICENSE](LICENSE) covers the code in this repository only.
It does not cover the data described below, the files derived from that data, or
any trademark. Each data source keeps its own terms, summarised here. This notice
describes the terms as the author understands them. It is not legal advice, and
anyone who reuses these files should read the linked terms themselves.

This project is non-commercial: it is an unaffiliated educational and portfolio
project. Several sources below allow use only on those terms.

## Files derived from the race data (jolpica-F1 and Ergast-lineage history)

The files listed under the two sections that follow are derived from race data
whose licence is CC BY-NC-SA 4.0 (jolpica-F1) or is reported to be that licence
(the Kaggle dataset). These derived data files are offered under the Creative
Commons Attribution-NonCommercial-ShareAlike 4.0 International licence,
<https://creativecommons.org/licenses/by-nc-sa/4.0/>. That means you must credit
the sources named here, indicate that the data was changed, not use it for
commercial purposes, and share anything you build from it under the same licence.

The files are:

- `artifacts/display/results.csv`, `qualifying.csv`, `races.csv`, `drivers.csv`,
  `constructors.csv`, `constructor_standings.csv`, `driver_standings.csv`,
  `status.csv` and `circuits.csv`
- `artifacts/features.parquet`
- `artifacts/tracking/2026_running_eval.csv`
- `artifacts/analysis/*.csv`
- the `data-seed` release asset (see "Release asset" below)

## jolpica-F1 (results, qualifying, standings and the calendar)

- Source: the jolpica-F1 API, `https://api.jolpi.ca/ergast/f1`. Its terms are at
  <https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md>.
- Licence of the data: CC BY-NC-SA 4.0. The licence of jolpica-F1's own source
  code is Apache-2.0, which is a different licence and does not cover the data.
- Attribution: credit jolpica-F1, link the licence, and say that the data was
  changed. The terms page states no separate attribution rule, so that duty comes
  from the licence itself.
- Non-commercial: jolpica-F1 states that the API is free for non-commercial use,
  and that commercial use needs a licence from its maintainers. Reselling,
  proxying, mirroring or repackaging the data for paid access is prohibited
  without their written consent.
- Share-alike: derived files are offered under CC BY-NC-SA 4.0, as stated above.
- Derived files: the files listed in the section above.

## Ergast-lineage history (1950 to 2024)

- Source: the Kaggle dataset `jtrotman/formula-1-race-data`
  (<https://www.kaggle.com/datasets/jtrotman/formula-1-race-data>), an
  Ergast-format export. Its description says the data up to 2024 was downloaded
  from the Ergast Motor Racing Database, and that later rounds come from
  jolpica-F1. The raw download is the `archive.zip` file in the seed asset.
- Licence of the Kaggle dataset: CC BY-NC-SA 4.0, as reported by Kaggle's
  metadata API. The rendered Kaggle page could not be read, so this was not
  checked against the page.
- Licence of the original Ergast data: not verified from Ergast. The Ergast site
  no longer serves its terms: `http://ergast.com/mrd/terms/` returns 404, and
  `http://ergast.com/mrd/` now shows unrelated content. Two secondary reports
  disagree. A directory listing (publicapis.io) says the Ergast API was offered
  for non-commercial purposes, and the Kaggle description says the data was
  published to the public domain. Neither is verified from Ergast, and this
  project does not rely on either.
- Handling: until the original terms are confirmed, these rows are treated as
  carrying at least the jolpica-F1 terms above.
- Derived files: the files listed under "Files derived from the race data", and
  the raw files in the seed asset (`circuits.csv`, `lap_times.csv`,
  `pit_stops.csv`, `sprint_results.csv`, `seasons.csv`, `constructor_results.csv`
  and the rest of the `data/*.csv` tree).

## OpenStreetMap (circuit layouts)

- Source: OpenStreetMap, <https://www.openstreetmap.org/copyright>.
  Attribution: © OpenStreetMap contributors.
- Licence: the Open Database Licence (ODbL) 1.0,
  <https://opendatacommons.org/licenses/odbl/1-0/>. A plain-language summary is at
  <https://opendatacommons.org/licenses/odbl/summary/>.
- Where attribution travels: each layout file carries the attribution and the
  licence link in its own `properties` block (`attribution` and `license`), and
  this notice repeats both. Anyone who redistributes the files must keep that
  attribution and the licence link with them.
- Share-alike: the files are outlines extracted from OpenStreetMap, which the
  OpenStreetMap Foundation's guidance treats as a derived database rather than a
  produced work. They are therefore offered under the ODbL 1.0. A public use of an
  adapted database must offer that database under the ODbL as well.
- Not verified: the ODbL's legal text, including how it defines a substantial
  extraction and an adapted database. The reading above follows the summary and
  the OpenStreetMap Foundation guidelines only.
- Derived files: `artifacts/display/circuit_layouts/*.json` (23 files).

## Open-Meteo (race-day weather)

- Source: the Open-Meteo Historical Weather API,
  `https://archive-api.open-meteo.com/v1/archive`. Terms:
  <https://open-meteo.com/en/terms>.
- Licence: CC BY 4.0, as the terms page states for the API data. CC BY 4.0
  requires attribution, so the attribution is required here, not optional.
- Attribution: Weather data by [Open-Meteo.com](https://open-meteo.com/). Open-Meteo's
  historical documentation also gives this acknowledgement for the underlying
  reanalysis data: "Generated using Copernicus Climate Change Service information
  2022."
- Non-commercial: the free Open-Meteo API may only be used for non-commercial
  purposes under its terms. This project uses it that way.
- Underlying data: the historical API serves reanalysis datasets from Copernicus
  and ECMWF. The call in `scripts/backfill_weather.py` does not name a model, so
  it takes the API's default selection. Which dataset actually served each value
  was not verified. The Copernicus and ECMWF licence terms were not verified
  either.
- Not verified: whether Open-Meteo sets any rule on redistributing stored copies
  beyond the CC BY 4.0 licence. Its licence page returned no text when checked.
- Derived files: `race_precip_mm`, `race_temp_c`, `quali_precip_mm` and the
  wet-versus-dry features in `artifacts/features.parquet`. The raw weather file
  `data/interim/race_weather.csv` is inside the `data-seed` release asset. Because
  those values are mixed into the race data files, the CC BY-NC-SA 4.0 terms above
  apply to them as well.

## Formula 1

- No licence to reuse Formula 1 results or timing data was found. Formula 1's legal
  notices reserve rights in what they call historical race data and live timing
  data, and they allow personal, non-commercial use of the site's material:
  <https://www.formula1.com/en/information/legal-notices.7egvZU48hzrypubGBNcQKt>.
- Formula 1's Terms of Use page, <https://account.formula1.com/#/en/terms-of-use>,
  could not be read, so it is not verified.
- FORMULA 1, GRAND PRIX and related marks belong to Formula One Licensing BV and
  other owners. This project is not affiliated with, endorsed by or sponsored by
  Formula 1.

## Model files

- `artifacts/serving/staging/model/` holds a model trained on the data above. Whether
  the licences above reach trained model weights has not been determined.

## Release asset

- The `data-seed` GitHub release asset is a snapshot of the `data/` tree used to
  seed continuous-integration runs. The asset published on 2026-07-11 predates the
  current packaging command, and it still contains `archive.zip` (the raw Kaggle
  download), the full `lap_times.csv` and `pit_stops.csv`, and the processed and
  interim files. It has not been changed. Replacing or removing it is tracked as a
  follow-up.

## Earlier commits

- Commits before the D0 calendar-reconciliation commit contain jolpica-derived and
  Ergast-lineage rows: the `artifacts/` data files have been committed since July
  2026, and older test files held copies of real result and qualifying rows. The git
  history has not been rewritten.

## Revisit when

- a new data source is shipped, or a source changes its terms.
