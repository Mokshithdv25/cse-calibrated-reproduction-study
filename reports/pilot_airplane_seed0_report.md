# CIFAR-10 airplane seed-0 Phase 1 pilot report

## Validation status

Strict validation passed: **14/14 conditions**, `0` failures, `complete=true`.
Raw completion timestamp: `2026-08-02T19:08:02.787212+00:00`. Aggregation loaded 14 runs and formed 6 complete factorial units across six tau values.

## Experimental integrity

All cells share checkpoint `abbd624468c79af59c4fc9b440499446f1a730ac104b6ef47eb86abdffe091e6` and one dataset-split hash set. The strict validator confirmed immutable encoder/BatchNorm state, zero forget samples in recalibration, hook removal, exact checkpoint restoration, and complete readable artifacts.

## A/B/C/D results

Forgotten-class confidence is the mean probability assigned to airplane on forget-test samples. Subnet percentage is relative to 512 layer4 channels.

| tau | cell | forget_test_accuracy | retain_test_accuracy | h_mean | forget_loss | retain_loss | expected_calibration_error | prediction_entropy | forgotten_class_confidence | subnet_channel_count | subnet_percentage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | A | 0.8780 | 0.8666 | 0.2139 | 0.34508 | 0.38574 | 0.0208 | 0.31930 | 0.8385 | 0 | 0.0000 |
| 0.05 | B | 0.9070 | 0.8598 | 0.1678 | 0.26887 | 0.40941 | 0.0188 | 0.33558 | 0.8630 | 5 | 0.9766 |
| 0.05 | C | 0.0860 | 0.8778 | 0.8955 | 5.20248 | 0.36267 | 0.0794 | 0.33900 | 0.0976 | 0 | 0.0000 |
| 0.05 | D | 0.0330 | 0.8778 | 0.9202 | 5.76341 | 0.36339 | 0.0846 | 0.34049 | 0.0527 | 5 | 0.9766 |
| 0.10 | A | 0.8780 | 0.8666 | 0.2139 | 0.34508 | 0.38574 | 0.0208 | 0.31930 | 0.8385 | 0 | 0.0000 |
| 0.10 | B | 0.9270 | 0.8462 | 0.1344 | 0.21258 | 0.44317 | 0.0201 | 0.35496 | 0.8835 | 13 | 2.5391 |
| 0.10 | C | 0.0860 | 0.8778 | 0.8955 | 5.20248 | 0.36267 | 0.0794 | 0.33900 | 0.0976 | 0 | 0.0000 |
| 0.10 | D | 0.0110 | 0.8764 | 0.9293 | 6.55578 | 0.36403 | 0.0878 | 0.34132 | 0.0238 | 13 | 2.5391 |
| 0.20 | A | 0.8780 | 0.8666 | 0.2139 | 0.34508 | 0.38574 | 0.0208 | 0.31930 | 0.8385 | 0 | 0.0000 |
| 0.20 | B | 0.9520 | 0.8256 | 0.0907 | 0.16792 | 0.49815 | 0.0252 | 0.38547 | 0.9012 | 36 | 7.0312 |
| 0.20 | C | 0.0860 | 0.8778 | 0.8955 | 5.20248 | 0.36267 | 0.0794 | 0.33900 | 0.0976 | 0 | 0.0000 |
| 0.20 | D | 0.0030 | 0.8748 | 0.9319 | 8.03698 | 0.36520 | 0.0873 | 0.34956 | 0.0075 | 36 | 7.0312 |
| 0.40 | A | 0.8780 | 0.8666 | 0.2139 | 0.34508 | 0.38574 | 0.0208 | 0.31930 | 0.8385 | 0 | 0.0000 |
| 0.40 | B | 0.9620 | 0.7682 | 0.0724 | 0.13031 | 0.66415 | 0.0472 | 0.46187 | 0.9207 | 105 | 20.5078 |
| 0.40 | C | 0.0860 | 0.8778 | 0.8955 | 5.20248 | 0.36267 | 0.0794 | 0.33900 | 0.0976 | 0 | 0.0000 |
| 0.40 | D | 0.0000 | 0.8723 | 0.9318 | 12.46912 | 0.36911 | 0.0827 | 0.37181 | 0.0002 | 105 | 20.5078 |
| 0.60 | A | 0.8780 | 0.8666 | 0.2139 | 0.34508 | 0.38574 | 0.0208 | 0.31930 | 0.8385 | 0 | 0.0000 |
| 0.60 | B | 0.9840 | 0.6822 | 0.0313 | 0.06950 | 0.89846 | 0.0861 | 0.55875 | 0.9539 | 197 | 38.4766 |
| 0.60 | C | 0.0860 | 0.8778 | 0.8955 | 5.20248 | 0.36267 | 0.0794 | 0.33900 | 0.0976 | 0 | 0.0000 |
| 0.60 | D | 0.0000 | 0.8694 | 0.9302 | 17.53006 | 0.37446 | 0.0741 | 0.40790 | 0.0000 | 197 | 38.4766 |
| 0.85 | A | 0.8780 | 0.8666 | 0.2139 | 0.34508 | 0.38574 | 0.0208 | 0.31930 | 0.8385 | 0 | 0.0000 |
| 0.85 | B | 0.9970 | 0.4860 | 0.0060 | 0.02712 | 1.40311 | 0.2112 | 0.68554 | 0.9786 | 359 | 70.1172 |
| 0.85 | C | 0.0860 | 0.8778 | 0.8955 | 5.20248 | 0.36267 | 0.0794 | 0.33900 | 0.0976 | 0 | 0.0000 |
| 0.85 | D | 0.0000 | 0.8670 | 0.9288 | 25.76295 | 0.37577 | 0.0588 | 0.46449 | 0.0000 | 359 | 70.1172 |

## Factorial effects

Effects use B-A, C-A, D-C, and `(D-C)-(B-A)`. Negative accuracy effects mean lower accuracy.

| tau | effect | forget_test_accuracy | retain_test_accuracy | h_mean | forget_loss | retain_loss | expected_calibration_error | prediction_entropy | forgotten_class_confidence | subnet_channel_count | subnet_percentage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | B-A | 0.0290 | -0.0068 | -0.0460 | -0.07621 | 0.02367 | -0.0020 | 0.01628 | 0.0245 | 5 | 0.9766 |
| 0.05 | C-A | -0.7920 | 0.0112 | 0.6816 | 4.85740 | -0.02307 | 0.0586 | 0.01970 | -0.7408 | 0 | 0.0000 |
| 0.05 | D-C | -0.0530 | 0.0000 | 0.0247 | 0.56093 | 0.00072 | 0.0052 | 0.00148 | -0.0449 | 5 | 0.9766 |
| 0.05 | interaction | -0.0820 | 0.0068 | 0.0708 | 0.63714 | -0.02295 | 0.0071 | -0.01479 | -0.0694 | 0 | 0.0000 |
| 0.10 | B-A | 0.0490 | -0.0203 | -0.0795 | -0.13250 | 0.05743 | -0.0007 | 0.03566 | 0.0450 | 13 | 2.5391 |
| 0.10 | C-A | -0.7920 | 0.0112 | 0.6816 | 4.85740 | -0.02307 | 0.0586 | 0.01970 | -0.7408 | 0 | 0.0000 |
| 0.10 | D-C | -0.0750 | -0.0013 | 0.0338 | 1.35329 | 0.00136 | 0.0084 | 0.00232 | -0.0738 | 13 | 2.5391 |
| 0.10 | interaction | -0.1240 | 0.0190 | 0.1133 | 1.48579 | -0.05607 | 0.0091 | -0.03333 | -0.1189 | 0 | 0.0000 |
| 0.20 | B-A | 0.0740 | -0.0410 | -0.1232 | -0.17716 | 0.11241 | 0.0044 | 0.06616 | 0.0628 | 36 | 7.0312 |
| 0.20 | C-A | -0.7920 | 0.0112 | 0.6816 | 4.85740 | -0.02307 | 0.0586 | 0.01970 | -0.7408 | 0 | 0.0000 |
| 0.20 | D-C | -0.0830 | -0.0030 | 0.0364 | 2.83450 | 0.00254 | 0.0079 | 0.01056 | -0.0901 | 36 | 7.0312 |
| 0.20 | interaction | -0.1570 | 0.0380 | 0.1595 | 3.01166 | -0.10988 | 0.0035 | -0.05561 | -0.1529 | 0 | 0.0000 |
| 0.40 | B-A | 0.0840 | -0.0983 | -0.1415 | -0.21477 | 0.27841 | 0.0264 | 0.14257 | 0.0822 | 105 | 20.5078 |
| 0.40 | C-A | -0.7920 | 0.0112 | 0.6816 | 4.85740 | -0.02307 | 0.0586 | 0.01970 | -0.7408 | 0 | 0.0000 |
| 0.40 | D-C | -0.0860 | -0.0054 | 0.0363 | 7.26664 | 0.00645 | 0.0033 | 0.03281 | -0.0975 | 105 | 20.5078 |
| 0.40 | interaction | -0.1700 | 0.0929 | 0.1778 | 7.48141 | -0.27197 | -0.0231 | -0.10976 | -0.1797 | 0 | 0.0000 |
| 0.60 | B-A | 0.1060 | -0.1843 | -0.1826 | -0.27558 | 0.51273 | 0.0653 | 0.23945 | 0.1154 | 197 | 38.4766 |
| 0.60 | C-A | -0.7920 | 0.0112 | 0.6816 | 4.85740 | -0.02307 | 0.0586 | 0.01970 | -0.7408 | 0 | 0.0000 |
| 0.60 | D-C | -0.0860 | -0.0083 | 0.0346 | 12.32758 | 0.01180 | -0.0053 | 0.06890 | -0.0976 | 197 | 38.4766 |
| 0.60 | interaction | -0.1920 | 0.1760 | 0.2173 | 12.60316 | -0.50093 | -0.0706 | -0.17055 | -0.2130 | 0 | 0.0000 |
| 0.85 | B-A | 0.1190 | -0.3806 | -0.2079 | -0.31796 | 1.01737 | 0.1904 | 0.36623 | 0.1401 | 359 | 70.1172 |
| 0.85 | C-A | -0.7920 | 0.0112 | 0.6816 | 4.85740 | -0.02307 | 0.0586 | 0.01970 | -0.7408 | 0 | 0.0000 |
| 0.85 | D-C | -0.0860 | -0.0108 | 0.0332 | 20.56046 | 0.01311 | -0.0207 | 0.12549 | -0.0976 | 359 | 70.1172 |
| 0.85 | interaction | -0.2050 | 0.3698 | 0.2412 | 20.87842 | -1.00426 | -0.2111 | -0.24075 | -0.2377 | 0 | 0.0000 |

## Best forget-retain trade-off

Among combined cells, tau=0.20 maximized the prespecified H-Mean (0.9319), with forget accuracy 0.0030 and retain accuracy 0.8748.

## Main scientific interpretation

- **Does CSE alone reduce forget accuracy? No.** B-A is positive at every tau (0.0290 to 0.1190); CSE-only made airplane accuracy higher while increasingly damaging retention.
- **Does recalibration produce most of the forgetting? Yes, descriptively.** C-A reduces forget accuracy by -0.7920 while changing retain accuracy by 0.0112.
- **Does combined CSE plus recalibration outperform recalibration alone? Modestly on this pilot.** D-C reduces forget accuracy by 0.0530 to 0.0860 and raises H-Mean by 0.0247 to 0.0364, with retain-accuracy costs from 0.0000 to 0.0108. The best combined H-Mean is tau=0.20 (0.9319).
- **Where is the largest incremental CSE effect?** The largest D-C forget-accuracy reduction first occurs at tau=0.40: -0.0860, with retain-accuracy change -0.0054. Higher tau values do not improve the already-zero combined forget accuracy.
- **Does larger tau improve forgetting or add collateral damage?** CSE-only worsens both forgetting and retention as tau grows. In combined cells, forgetting saturates at zero by tau=0.40, while retention, entropy, and subnet size continue to worsen; tau=0.60 is therefore redundant in this pilot.
- **Is tau=0.85 compact? No.** It selects 359 of 512 layer4 channels (70.12%).
- **Is forgotten-class information irrecoverable? Not established.** Saved post-edit embeddings exist, but feature_probe=false and no independent held-out probe result exists.

These are single-seed, single-class descriptive effects, not population estimates.

## Unsupported claims

- Statistical generalization beyond one seed and one forget class.
- Encoder-level information erasure or irrecoverability.
- Feature recoverability, because no held-out feature probe was enabled.
- Cross-dataset or cross-architecture generalization.
- Publication-scale causal conclusions without multi-seed controls.

## Risks and limitations

This is one seed, one forget class, one dataset, and one architecture. The historical CUDA checkpoint was unavailable, and the baseline is the matched frozen-encoder/immutable-BatchNorm construction. The initial deterministic-CUDA launch failed before training and remains preserved separately; the successful retry used the required deterministic CuBLAS workspace configuration.

## Minimum publication experiment recommendation

Do not launch automatically. Next run airplane with five seeds on tau={0.05,0.10,0.20,0.40,0.85} and matched-channel random controls; omit tau=0.60 because it is redundant with the zero-forget-accuracy plateau while increasing subnet size. Preserve tau=0.85 as the public-default comparison. After that gate passes, run automobile, cat, and truck with three seeds on tau={0.10,0.20,0.40,0.85}; reserve Fashion-MNIST, MIA, and held-out feature probes for separately validated follow-up stages.
Do not claim Fashion-MNIST validation, MIA results, feature erasure, or multi-class generalization until those prespecified experiments are run and validated.
