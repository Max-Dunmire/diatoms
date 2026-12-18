# How many species should the preview show?

The selected ConvNeXt-Tiny + DINOv2 model can show five choices just when its scores are spread across several species. This display rule recovered 280 of the 307 additional hits available in ranks four and five while expanding 35.29% of lists. All identifications still need expert review.

## Results on known species

Each hit means the dataset label appears somewhere in the visible list. The ranking stayed fixed. The grouped validation set contains 10,755 crops from 48 parent images. Rare species have fewer than 100 grouped training crops.

| Display | Mean choices | All crops | Rare crops (624) | Additional hits over three |
|---|---:|---:|---:|---:|
| Three | 3.00 | 94.42% | 67.95% | 0 |
| Four | 4.00 | 96.16% | 76.92% | 187 |
| Five | 5.00 | 97.28% | 82.37% | 307 |
| Expand on high entropy | 3.71 | 97.02% | 81.89% | 280 |
| Expand on high combined probability of ranks four and five | 3.72 | 97.09% | 81.73% | 287 |

The preview offers the entropy rule because it reuses the existing calibration screen and recovered 87 of the 90 extra rare hits. Both rules expand at or above their own median on 2,751 separate calibration crops. Expanding the same number of lists uniformly at random would recover about 108 extra hits in expectation for the entropy budget. The second rule gained seven more hits across all crops while opening slightly more lists. This comparison does not establish a preferred rule for real users.

Compared with always showing three, the entropy rule gained 2.60 percentage points overall (95% interval +1.85 to +3.49) and 13.94 points for rare species (+8.43 to +18.28). We sampled 48 parent names with replacement 5,000 times, seed 42, with the models and cutoffs fixed. The intervals describe sampling variation on the development set and omit model selection and calibration uncertainty. The observed 3.37 point rare top-three advantage of ConvNeXt alone over the blend was uncertain (−1.31 to +7.33).

[Full paired results](comparison.csv) · [Random expansion control](random_control.csv) · [Screen by frequency](entropy.csv) · [Calibration and detection plots](../confidence/curves.png)

## Why review remains mandatory

The lower entropy group contained 6,960 known crops, with 60 top-three errors. Only 132 of 624 rare cases fell into this group, compared with 5,974 of 8,357 common cases. Among development specimens from unsupported species, 75 of 309 in familiar genera and 16 of 87 in unfamiliar genera also fell below the cutoff. These 91 specimens would receive short lists of plausible but unsupported names. The preview uses the cutoff only to open the extra two choices. It cannot determine whether the species is supported.

## Where to investigate next

Three rare Sellaphora species accounted for 72 of 200 rare top-three misses. Of those 72, showing five recovered 31. The largest single confusion was *S. crassulexigua* with *S. nigri* ranked first in 19 misses across five parents. For rare crops whose longer side was 97–224 pixels, top-three coverage was 61.64% (391 crops). It was 79.22% at 225–448 pixels (154 crops). The groups differ in source and species composition. A controlled resolution comparison should resize the same original crops for each condition.

[Species counts](species.csv) · [Most frequent misses](miss_pairs.csv) · [Native size and aspect ratio](geometry.csv)

## Blinded review

Open the private [offline panel](../../../data/blind-review-v1/review.html) locally. Complete the identifications without looking at the private key. Download the ratings before closing the tab. A partial file can be loaded later. Keep the images local pending reuse permission.

The panel samples four examples from each of six groups using seed 42, without repeating species or parent names. These groups cover rare hits lost by blending, unfamiliar species with low entropy, other confident misses, recoveries at ranks four and five, difficult misses outside five, and confident correct first choices. The first group takes precedence for overlapping cases. Labels and model outputs are excluded from the HTML. The sample intentionally emphasizes errors and cannot estimate population accuracy. No expert responses have been collected.

After all ratings are complete, run `python blind_review.py --join ratings.json data/blind-review-v1/paired.json` from the project root. The join preserves original labels and proposed names separately. Exact name mismatches need review for synonyms and spelling.

## Local use and timing

Run from the project root with the project Python environment. The versioned original bundle stays intact. The project launcher includes the optional display mode and reference cache.

```bash
python local_review.py --bundle data/review-convnext-v1 --adaptive
```

Without the flag, the display starts with three candidates. Both modes let the reviewer open or collapse ranks four and five.

The [CPU benchmark](latency.json) used two PyTorch threads and the same 30 warm validation crops in alternating order. Reusing the ZIP directory reduced the median from 244 to 119 ms and the 95th percentile from 306 to 127 ms. Launch through the first serialized result took 6.82 seconds, including imports and integrity checks. Peak process memory was 694 MiB. Timings include decoding, both model branches, five reference lookups and JSON serialization. Browser rendering, HTTP transfer and target-device performance remain unmeasured. The OS file cache was not cleared.

Regenerate from the project root with `python shortlist_study.py`, `python plot_confidence.py reports/convnext-blend/confidence`, `python blind_review.py` and `python benchmark_shortlists.py`. Only validation, calibration and development unknowns enter the study. The final grouped test and final D25 reserve remain sealed.
