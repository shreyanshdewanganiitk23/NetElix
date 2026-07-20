# Place the AIgnition 3.0 dataset here

This directory is intentionally empty. The challenge dataset is treated as
confidential (per the submission's data-handling requirements) and is not
included in this submission.

To run the pipeline from raw data, place the three official AIgnition
dataset files here, named exactly:

```
google_ads_campaign_stats.csv
meta_ads_campaign_stats.csv
bing_campaign_stats.csv
```

Then run `python preprocess.py` from the `submission/` directory.

**This step is optional.** The cleaned/derived data (`../canonical/`) and
every forecast/budget-simulation artifact are already included in this
submission, so the prototype runs immediately without it.

For the exact expected schema of each file, see `../../sample_data/` (small,
non-confidential samples) and `../../README.md` §8.
