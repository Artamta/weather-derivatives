# The project in 8 pictures

Plain-language guide to what this thesis is about. Each picture makes one point.
(Numbers come from WFP/UN retail prices for 170 Indian cities, World Bank and Chicago futures prices, NOAA's El Niño
index and ERA5 weather data. They are preliminary; see the notes under each picture.)

---

## Part 1 · Bad weather → higher prices

### 1. Rain at harvest time → onion prices ×5
![onion](figures/08_1_onion_rain.png)

In October–November 2019, Nashik (India's onion belt) got about **198 mm of rain instead of the normal ~83 mm**, right
when onions are harvested and stored. The crop rotted, supply fell, and the average Indian onion price went from
**₹20/kg in June to ₹98/kg in December 2019**. *Weather event → supply shock → price spike.*

### 2. Tomato 2023: three times a normal July
![tomato](figures/08_2_tomato_2023.png)

Every grey line is one normal year. 2023 (red) had a heatwave during planting and then floods in July.
Tomatoes cost **₹120/kg in July 2023 vs about ₹40 in a normal July**, then fell back within two months.
Vegetables react fast and hard because they can't be stored.

### 3. Wheat 2022: a hot March in India moved the world price
![wheat](figures/08_3_wheat_2022.png)

① March–mid-April 2022 was **2.8 °C hotter than normal** in the wheat belt, and above 35 °C the grain stops filling.
② India's harvest shrank and atta (wheat flour) kept getting more expensive.
③ India banned wheat exports on 13 May 2022 and the world wheat price jumped again (~5–6% in two days), on top of
the bigger shock from the war in Ukraine. *An Indian weather event became a global price event.*

### 4. El Niño → palm oil
![palm](figures/08_4_elnino_palm.png)

El Niño (red bars) brings drought to Indonesia and Malaysia, where palm oil is grown. About **6–18 months later
palm oil tends to get more expensive** (statistically: about +8% after 18 months). India imports more palm oil
than any other cooking oil, so this reaches Indian kitchens. A strong El Niño is under way right now (late 2026).

---

## Part 2 · A weather derivative = insurance that pays on the weather itself

### 5. How the contract pays: Delhi summer heat
![delhi contract](figures/08_5_delhi_cdd_contract.png)

**Cooling degree days (CDD)** measure how hot a summer is: each day, count the degrees above 24 °C, then add up
May–June. The contract pays **₹1,000 for every CDD above a typical summer**. Who would buy it? A power company
(AC demand explodes) or a business hurt by extreme heat. Red years would have paid. 2024's heatwave would have paid
**₹1.07 lakh**. Averaging what it would have paid over 46 years gives the **fair price ≈ ₹18,500**; a seller adds a
risk margin (~₹24,500).

### 6. The contract's value changes as information arrives
![value 2024](figures/08_6_value_through_2024.png)

Before May, nobody knows how hot the summer will be, so the value is just the historical average (~₹15–28k).
Once the season starts, every hot day adds to the payout and the value climbs. During the June 2024 heatwave it shot
up, ending at ₹1.07 lakh. **A good forecast would let you see this earlier.** That is the core idea of the thesis.

---

## Part 3 · When do forecasts make the price better? (the new part of this thesis)

### 7. A forecast only helps once it covers the days that matter
![forecasts](figures/08_7_when_forecasts_help.png)

Wheat heat contract (1 Mar – 15 Apr). Even a **perfect** 15-day weather forecast is useless before the season
because it only covers early March, which is rarely hot. Thirty days in, the same forecast removes almost all pricing
error. A perfect **6-week (S2S)** forecast helps already two weeks before the season. El Niño outlooks did not help
here. These bars are the *best case*; the next step is testing **real** ECMWF forecasts, which will score lower.

### 8. Mumbai rain contract, and why the data source matters
![mumbai](figures/08_8_mumbai_rain_contract.png)

India's first exchange-traded weather contract (NCDEX RAINMUMBAI, May 2026) pays ₹50 per mm that June–September rain
is above or below normal. A typical year swings by about ±₹19,000 per lot. But satellite-model data (ERA5) recorded
only ~70 mm on 26 July 2005, when the Mumbai station measured ~944 mm, so a real contract must use **IMD station
data**.

---

### What is still missing
* Indian prices for more commodities and districts (CEDA, Ashoka) and proper district-level weather (Google Earth Engine)
* Real forecasts (ECMWF medium-range and S2S) instead of "perfect" ones in picture 7
* IMD station rainfall for the Mumbai contract
