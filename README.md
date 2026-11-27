# Turbo.kg car listings: scraper and exploratory analysis

A small data project from the AI Data Scientist programme (Bishkek, 2026).

## What is here
- `turbo_parser.py` collects listings from Turbo.kg with `requests` and BeautifulSoup (retries, a shared session, regular expressions for price and year) and saves them to CSV.
- `turbo_cars.csv` is the result: 480 unique listings, 33 columns (price, year, mileage, engine, gearbox, body, steering wheel side, region and others).
- `turbo_eda.py` cleans the data and builds the plots in `plots/`.

## What the analysis does
- Merges duplicate columns (mileage, year, gearbox) and fills gaps with the median or the mode.
- Uses regular expressions to take engine volume and fuel type out of one free-text engine field.
- Plots price, year, mileage, engine volume, fuel, body type, steering wheel side and gearbox, then plots price against each factor.
- Ranks factors by Spearman correlation with price (`plots/plot_10_correlation.png`).

## Limits
- One snapshot of the site, not a time series, so it cannot show how prices changed.
- Missing values were filled with the median or mode, which smooths real differences.
- Correlation only, no regression model and no prediction.

## Run
```
pip install -r requirements.txt
python turbo_eda.py
```
Run it from this folder: the script reads `turbo_cars.csv` and writes the plots next to it.
