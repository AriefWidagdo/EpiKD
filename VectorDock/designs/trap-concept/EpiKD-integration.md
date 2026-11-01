# VectorDock → EpiKD: model integration design

**Status:** proposed design. No forecasting code or saved model changes in this task. No measured forecast improvement.

**Decision:** use manual VectorDock traps with QR identification and phone capture as the first measurement system. Train a named `EpiKD-Vector` experiment only after paired trap observations and dengue outcomes exist. Preserve the existing EpiKD forecast as the control and fallback.

See the [phone capture specification](../../PHONE_CAPTURE_SPEC.md) for identification, sample records, upload, Modal jobs and review. The fixed-camera drawings and HTML viewer are reference illustrations, not the selected capture workflow.

## 1. What the trap can add

EpiKD already reads case history, calendar, climate, regional metadata and neighbor incidence. VectorDock can add observations of local mosquito activity. Weather describes conditions that can support mosquitoes. Trap measurements describe what the sampling device actually catches.

- **Adult catch rate:** an index of adult mosquito activity for this trap and placement. A gravid trap samples a selected part of the mosquito population. Generic mosquito counts are not confirmed female Aedes counts.
- **Egg collection rate:** an index of oviposition activity on a standardized strip. It is not a count of future adults or infected mosquitoes.
- **Ambient temperature and humidity, optional:** local conditions at the sampling site from a separate valid measurement system. Phone capture does not supply these channels. They may add information beyond district climate, but may also be redundant.
- **Sampling quality:** whether low counts represent a usable zero, inadequate coverage or a failed measurement.

The hypothesis is that these observations explain some forecast errors that case history and climate cannot explain. Neither the direction nor the lead time is fixed in advance. There is no assumed universal 4–8-week warning interval and no fixed mosquito-to-dengue conversion.

## 2. Data flow

1. A worker scans the trap QR code, selects the installed card or strip sample, and records its removal time and condition. The worker takes a phone photo and confirms it. The app uploads the photo with its sample record.
2. A CPU upload API saves the image and requests an asynchronous Modal job. SAM3 proposes detections and an annotated image. Human review selects one result and accepts or corrects the count. Retakes remain images of the same sample; their counts are not added. Automatic acceptance requires a separately validated policy.
3. An interval ledger combines counts with physical sampling time, service events and record availability. It retains the source images and measurement versions.
4. A feature builder creates site features and sampled-district aggregates using only records available at the forecast issue time.
5. A new monthly feature schema feeds the existing EpiKD encoder and its 1-, 2- and 3-month heads. A matched no-trap model provides the control.

During the hackathon, steps 1–4 can produce real operational observations. An unchanged EpiKD forecast can appear beside them. Step 5 requires learned parameters and paired outcomes. It is not established by connecting an endpoint or drawing a fusion diagram.

## 3. Make the physical design serve the measurement

- Give the station a stable `trap_id` and QR label. Register its `site_id`, GPS location and audited district code under a `deployment_id`. Log placement height, indoor/outdoor status, housing context and installation date. A move starts a new deployment record.
- Give each adult card a `cartridge_id` and each egg strip a `strip_id`. Link each physical exposure to a `sample_id`. A replacement starts a new sample and measurement period. A photo retake does not.
- Hold the card and strip dimensions, lure, entry geometry and placement protocol constant. Record `trap_design_version` and `lure_version`. A geometry change can change catch efficiency.
- Use a repeatable phone position or service jig, fixed collection surface, scale marks and diffuse lighting. Check that the full active surface is visible and in focus. The trap does not require a fixed camera or onboard power.
- Keep the adult and egg collection zones separate. Test the assembled device against reference traps. Co-located modules can compete for females; separation does not prove independence.
- Record fill condition, dry-out, flooded or obscured cards, adhesive failure and service visits. A clear photo does not certify physical trap operation.
- Add local temperature and humidity only if a separate validated logger supplies them. Put any DHT22 in a ventilated shade shield away from heat and wet headspace. It does not measure water level or certify trap operation.
- Validate emergence prevention and servicing before field use. Screens and adult adhesive alone are not a complete safety system.

The model needs reproducible observations more than maximum catch. Never change lure strength or move a trap to a hotspot without recording the change.

## 4. Raw record contract

### Site and deployment registry

`site_id`, `trap_id`, `deployment_id`, `district_code`, coordinates, placement metadata, `trap_design_version`, `lure_version`, active deployment interval and planned sampling schedule.

### Images and count intervals

`sample_id`, `image_id`, `upload_id`, image hash, `trap_id`, `deployment_id`, `cartridge_id` or `strip_id`, `installed_at`, `removed_at`, `captured_at`, server `received_at`, quality result, candidate detections, accepted count, taxon label and verification level, detector version, processing status, review status, server `available_at`, and revision identifier.

For adults, retain the card's physical exposure interval and one accepted final count. The first protocol removes and replaces each card at service. Retakes and repeated images of an unchanged card are not new catches. Do not sum their counts or infer daily arrivals from the final photo.

For eggs, retain strip installation and removal times, exposed area, final accepted egg count and the time at which that count becomes available. A weekly final count does not establish the day on which each egg appears. Multiple photos remain evidence for one sample.

Keep the candidate model output separate from the accepted measurement. A correction creates a new accepted-measurement revision. It does not rewrite the source image, model output or an earlier forecast snapshot.

### Operation and environment

Physical capture status, image/readout status, service/reset events, reservoir and adhesive checks, timestamps, and local control events such as fogging or clean-up where known. If a separate logger exists, retain temperature in °C, relative humidity in % and sensor validity. Otherwise those channels are unavailable.

Keep physical capture time separate from phone connectivity and upload time. A passive trap can keep sampling without a network connection. A later usable photo and service record may recover that interval. If the catch or operation cannot be reconstructed, the interval is missing, not a zero catch.

## 5. First feature set

Use a small feature set before adding many derived lags. Names below are proposed, not existing input fields.

- `adult_log_rate_28d`: `log1p(accepted adult catches / countable trap-days)` from completed standardized card exposures over the trailing 28 days. A trap-day is 24 h of known usable physical sampling with a reconstructable count. Count each sample once. This is not mosquitoes per square metre.
- `egg_log_rate_28d`: `log1p(accepted eggs / valid strip-days)` for completed standardized strip exposures in the window. Keep strip area and protocol fixed. Do not call this a standard published ODI without matching its definition.
- `adult_positive_site_fraction_28d`: fraction of qualifying fixed sites with an accepted adult catch during the common window. Require comparable usable exposure; an unobserved site is not a negative site.
- `trap_air_temp_mean_28d`, optional: time-weighted mean ambient air temperature in °C from a separate valid logger. Phone-only capture leaves this unavailable.
- `trap_air_rh_mean_28d`, optional: time-weighted mean relative humidity in % from a separate valid logger. Phone-only capture leaves this unavailable.
- Per-channel valid-exposure fraction, observed-site fraction, number of qualifying sites, measurement age in days, and availability flags.

Only use completed count intervals contained in the declared window and available by the issue time for the first implementation. This excludes boundary-crossing intervals instead of inventing a daily split. Retain the excluded exposure in coverage accounting. More efficient interval-censored aggregation is a later named method.

Short-term change and local seasonal anomalies are later experiments. Fit any anomaly baseline using permitted earlier data only. A new station has no validated seasonal baseline on day 1.

### Aggregation rule

Compute rates per site first. Combine them within predefined placement strata. Use fixed, documented site or stratum weights to describe the sampled area. Do not simply sum counts as the network grows. Publish the sampling coverage with every aggregate.

An observation from one yard is a site indicator, not district-wide density. With sparse or biased sampling, label the output a sentinel-site aggregate. Enable district-level model use only under a declared coverage and representativeness policy. The minimum network size and exposure thresholds need pilot evidence; this design does not invent a sufficient trap count.

## 6. Forecast clock and missingness

The current EpiKD clock is monthly, with a 24-month history and direct horizons 1–3 months after issue month. Keep that clock for the first experiment. Hourly observations do not turn the exported monthly model into a daily forecast.

Store feature snapshots with `region`, `feature_month`, `issue_time`, `window_start`, `window_end`, `computed_at`, `available_at`, values, coverage and measurement versions. Build a distinct as-of snapshot for every historical forecast origin.

Example: an egg strip is installed on 28 October and read on 4 November. The 31 October forecast cannot use its final count. Do not prorate that final count backward into October. Late review and revised counts must not overwrite the inputs saved for an earlier prediction.

An accepted, countable interval with no catches is a real zero. Unavailable uploads, unreadable cards, missing strips and insufficient coverage produce missing values and an unavailable flag at that issue time. A later accepted upload can support a later forecast, not revise an earlier input snapshot. Fit imputation and scaling on the training fold only. Quality flags do not guarantee good forecasts; test the missing-data behavior.

## 7. Model design: reuse the encoder, change the trained input contract

**Control:** existing types of EpiKD input → existing encoder family → count distributions for horizons 1–3.

**Challenger:** the same inputs plus vector/environment values, masks and quality features → expanded input projection → the same encoder family and horizon heads.

Keep case targets in their original units. For the neural model, retain the negative-binomial count likelihood and derive event probabilities from the fitted count distribution. Trap observations do not become dengue labels or an independent outbreak classifier. If model parameters change, regenerate all distributions, intervals and event probabilities consistently. Refit alarm cutoffs only on the designated calibration period.

Start with a feature experiment, not a new memory mechanism. Run a matched tree comparison as well as KDA. This distinguishes a useful new data source from a backbone claim. New inputs do not establish that KDA is superior.

### What the inspected code actually supports

- `EpiKD/EpiKD_Experiment.py:319`: `load_and_validate_data()` selects a fixed climate whitelist and then discards other columns. Adding sensor columns to the CSV does not include them automatically.
- `EpiKD/EpiKD_Experiment.py:916`: `_window_features()` supplies a value and finite flag for each selected climate field. Reuse this pattern for a separate vector feature group. The current loop does not enforce per-record `available_at`.
- `EpiKD/EpiKD_Experiment.py:713`: `fit_preprocessor()` fits training-only transforms, but scaling-column positions depend on the climate schema. Extend these positions by feature name; do not silently move the neighbor features.
- `EpiKD/EpiKD_Experiment.py:974` and `:1140`: training windows and inference histories need the same origin-specific vector snapshot policy. A final-data join alone can leak late readings and reviews.
- `EpiKD/EpiKD_Experiment.py:1656`: `EpiKD.input_proj` depends on feature count. Old neural weights do not automatically consume new columns. An optional warm start must map old columns by name and test base equivalence before learning new weights.
- `EpiKD/lightgbm_artifact.py:72` and `EpiKD/predict_lightgbm.py:46`: saved tree artifacts enforce input schema and feature-code identity. Old trees cannot learn new features during inference.

Use a new experiment entry point and a new export directory. Proposed modules: `vector_measurements.py` for interval validation; `vector_features.py` for as-of site/district snapshots; `epikd_vector_experiment.py` for the matched model experiment. `USE_ENTOMOLOGY=False` remains the default until the experiment is deliberately selected. Do not edit the preserved deployment feature pipeline merely to make the old artifact accept more columns.

Once a challenger passes validation, export its feature schema, training cutoff, detector/measurement versions, site/stratum weights, quality policy, preprocessing, model weights, thresholds, cutoffs and provenance together. Route unsupported or unavailable observations to the unchanged baseline when an exact baseline fallback is required. Missingness flags alone do not guarantee baseline-equivalent predictions.

## 8. Data limitation and hackathon boundary

The existing 2004–2024 panel has no VectorDock measurements. Marking the entire fitting era as missing can exercise the new schema, but cannot teach a model the meaning of future trap values. Fine-tuning needs real trap observations paired with later reported dengue outcomes. A 24-month input window does not require 24 months of trap data, but short paired history still limits what can be learned.

If compatible historical trap records and local case outcomes exist, audit their geography, protocol, units and availability before use. Data from a different trap design or country is not automatically interchangeable. Do not manufacture mosquito values from rainfall and present them as new field evidence.

The hackathon deliverable is a working measurement-to-feature connection and an unchanged baseline forecast beside it. A separate synthetic replay can test code paths if clearly labelled. Do not attach an arbitrary multiplier to EpiKD risk, pretend a new sensor stream has trained weights, or report a forecast gain from synthetic data as a real result.

## 9. How to decide whether it strengthens EpiKD

1. Validate adult and egg counts against independent labels. Include debris, overlap, wet surfaces, lighting changes and negative images. Hold out devices/sites when testing measurement transfer. Validate taxon/sex labels separately if used.
2. Pair trap snapshots and district outcomes at the same geographic scale. Preserve release dates for both. A high correlation or a seasonal lag plot is exploratory, not proof of incremental forecasting value.
3. For the phone-first experiment, compare no trap features against accepted adult and egg features. If separate logger data later exists, add logger-only and combined arms. All arms use the same updated surveillance/climate, fitting cutoff, forecast origins, targets and outcome access. Keep measurement-quality and availability controls matched where possible. Add a coverage-only negative control to check whether deployment patterns explain apparent gains.
4. Fit scalers, feature choices, detector acceptance rules and model settings before each scoring period. Use forward-held-out periods. Use held-out sites or districts when enough data supports that test. Never randomly split adjacent images or overlapping monthly forecast rows to claim independent predictive evidence.
5. Primary forecast endpoint: lower macro scaled WIS on matched held-out forecasts. Also report horizon-specific scores, interval coverage and width, case bias, and h1 event sensitivity at the frozen false-alert operating point. Measure h2/h3 separately.
6. Use paired calendar-block comparisons when enough months exist. The existing 6-month-block approach cannot produce strong evidence from a few weeks. Report the number of independent outcome months and sampled districts. Keep a no-trap fallback if the gain does not persist or coverage is inadequate.

A successful result is a reproducible gain over a fair no-trap control, not a busier dashboard or more confident-looking intervals.

## Sources

- Local implementation: `EpiKD/EpiKD_Experiment.py`, `EpiKD/EpiKDv1.1Astra/astra_data.py`, `EpiKD/lightgbm_artifact.py`, `EpiKD/predict_lightgbm.py`, and `EpiKD/OVITRAP_DESIGN.md`.
- Sasmita et al. (2021), [Ovitrap surveillance in Bandung](https://doi.org/10.1371/journal.pntd.0009896): 14-month local study; placement affects indices; monthly indices associate with local dengue cases. This is not a nationwide forecast-gain estimate.
- Bowman et al. (2014), [Systematic review of vector indices and dengue transmission](https://doi.org/10.1371/journal.pntd.0002848): mixed associations, weak study designs and no reliable universal transmission threshold. This is an older review, not a current exhaustive evidence search.
