# MapNet Experiments and Dataset Comparison — Parrot Bebop

## 1. Overview

This document summarizes the MapNet training experiments conducted for 6-DoF pose estimation of the Parrot Bebop drone.

The experiments cover four versions of the Bebop dataset:

- **v2_0**
- **v2_2**
- **v2_3**
- **v3_1**

All reported experiments use the MapNet architecture.

The purpose of this analysis is to:

1. Document the evolution and composition of the Bebop datasets.
2. Compare different MapNet training configurations within each dataset version.
3. Analyze geometric position and orientation errors.
4. Evaluate the effect of different pose representations (W2C and C2W).
5. Study the effect of increasing the number of videos and image sampling frequency.
6. Identify the best-performing training configuration for each dataset version.
7. Compare the best models across all four versions.

The evaluation focuses on geometric pose errors rather than training and validation losses alone.

---

# 2. Dataset Evolution and Composition

The four dataset versions were created through successive modifications to the original Bebop dataset.

The modifications involve the number of videos, image extraction frequency, and pose representation.

## 2.1. Dataset version differences

| Version | Videos | Extraction frequency | Pose convention | Description |
|---|---:|---:|---|---|
| v2_0 | 5 | 2 FPS | W2C | Original dataset containing five videos used for training and testing. |
| v2_2 | 16 | 2 FPS | W2C | Original five videos plus eleven additional videos. |
| v2_3 | 16 | 2 FPS | C2W | Same sixteen videos as v2_2, with poses represented using the appropriate drone coordinate convention. |
| v3_1 | 5 | 15 FPS | C2W | Same five original videos as v2_0, but with a higher image extraction frequency. |

**Important:** The number of videos refers to the total videos included in the dataset, considering training and testing sequences.

## 2.2. v2_0 — Original dataset

The first version contains five videos extracted at 2 frames per second.

This dataset was used as the initial benchmark for MapNet training.

Its main characteristics are:

- Five original videos.
- Image extraction frequency of 2 FPS.
- W2C pose representation during training.
- Approximately 1,314 extracted images, excluding the 15 reference images used for the COLMAP alignment procedure.
- 284 validation images in the main MapNet evaluation.

The limited number of images and sequences provides the initial baseline for evaluating the pose estimation pipeline.

## 2.3. v2_2 — Dataset expansion

Version v2_2 extends the original dataset by incorporating eleven additional videos.

Consequently, the dataset contains sixteen videos in total.

The main characteristics are:

- Sixteen videos.
- Original five videos plus eleven additional videos.
- Image extraction frequency of 2 FPS.
- W2C pose representation.
- 508 validation images used in MapNet evaluation.

The purpose of this version was to increase the diversity of the training and evaluation data by incorporating additional drone trajectories and viewpoints.

However, the poses retain the W2C representation.

## 2.4. v2_3 — Pose representation correction

Version v2_3 uses the same sixteen videos as v2_2.

The main modification is the pose representation.

Unlike v2_2, which uses W2C, v2_3 uses C2W, representing the camera pose in the world coordinate system.

Its characteristics are:

- Sixteen videos.
- Same video sequences as v2_2.
- Image extraction frequency of 2 FPS.
- C2W pose representation.
- 508 validation images used in MapNet evaluation.

This version makes it possible to investigate the behavior of MapNet using a different pose representation without intentionally changing the video collection.

However, differences between the versions should still be interpreted considering the complete preprocessing and coordinate-conversion pipelines.

## 2.5. v3_1 — Increased image extraction frequency

Version v3_1 returns to the original five videos used in v2_0.

The main modification is the image extraction frequency.

Instead of extracting two frames per second, v3_1 extracts fifteen frames per second.

Its characteristics are:

- Five original videos.
- Same video collection as v2_0.
- Image extraction frequency of 15 FPS.
- C2W pose representation.
- 1,553 validation images used in MapNet evaluation.

Increasing the extraction frequency substantially increases the number of available images and provides denser temporal sampling of the drone trajectories.

Compared with v2_0, the sampling frequency increases by a factor of 7.5.

This produces a denser dataset without introducing additional video sequences.

An important consideration is that consecutive images extracted at 15 FPS are more temporally correlated than images extracted at 2 FPS.

Therefore, increasing the number of images does not necessarily produce an equivalent increase in independent visual information.

## 2.6. Overall dataset comparison

| Characteristic | v2_0 | v2_2 | v2_3 | v3_1 |
|---|---:|---:|---:|---:|
| Total videos | 5 | 16 | 16 | 5 |
| Original videos | 5 | 5 | 5 | 5 |
| Additional videos | 0 | 11 | 11 | 0 |
| Extraction frequency | 2 FPS | 2 FPS | 2 FPS | 15 FPS |
| Pose representation | W2C | W2C | C2W | C2W |
| Validation images evaluated | 284 | 508 | 508 | 1,553 |
| Common validation images | 264 | 508 | 508 | 1,553 |

**Note:** The number of validation images is not the total number of images in each dataset. It corresponds to the images available in the validation split and used in the reported MapNet evaluations.

The number of common images refers to the intersection used in comparisons within each version.

The different validation sizes mean that cross-version comparisons are not fully controlled evaluations over an identical image set.

---

# 3. Experimental Methodology

All experiments documented in this report use the MapNet architecture.

Different training configurations were evaluated to investigate their effects on geometric pose estimation.

The configurations include:

- Baseline training.
- Extended training.
- Reduced learning rate.
- Modified weight decay.
- Different random seeds.
- Different sequence sampling intervals.

The evaluation considers the following metrics:

| Metric | Description |
|---|---|
| Position mean | Mean Euclidean position error in XYZ, in meters. |
| Position median | Median Euclidean position error, in meters. |
| Position standard deviation | Standard deviation of position errors, in meters. |
| Position RMSE | Root mean squared position error, in meters. |
| Position P95 | 95th percentile of position errors, in meters. |
| Orientation mean | Mean angular orientation error, in degrees. |
| Orientation median | Median angular orientation error, in degrees. |
| Orientation standard deviation | Standard deviation of angular errors, in degrees. |
| Orientation P95 | 95th percentile of orientation errors, in degrees. |
| Best validation loss | Lowest validation loss recorded during training. |
| Best epoch | Epoch at which the lowest validation loss was obtained. |

Position errors are computed using the Euclidean distance between predicted and ground-truth XYZ coordinates.

Orientation errors represent the angular difference between predicted and target orientations.

The standard deviation provides additional information about the dispersion of the errors.

A lower standard deviation indicates that the errors are more concentrated around their mean, although it does not necessarily imply a lower average error.

The training and validation losses are optimization metrics and should not be interpreted as direct geometric errors.

---

# 4. MapNet Experiments — v2_0 (W2C)

## 4.1. Training experiments

Nine training runs were identified:

1. `bebop_mapnet`
2. `bebop_mapnet_500`
3. `bebop_mapnet_lr5e-5`
4. `bebop_mapnet_seed42`
5. `bebop_mapnet_skip20`
6. `bebop_mapnet_skip5`
7. `bebop_mapnet_wd1e-4`
8. `bebop_mapnet_wd1e-4_100`
9. `bebop_mapnet_wd1e-4_2000`

The experiment `bebop_mapnet_wd1e-4_100` was interrupted and completed only 27 training epochs.

All nine runs have evaluation artifacts, but the interrupted experiment should be interpreted separately from the longer training experiments.

## 4.2. Evaluation methodology

The evaluation was performed on the validation split.

The number of evaluated images varies between experiments:

- Most experiments: 284 images.
- `skip20`: 264 images.
- `skip5`: 294 images.

To ensure a more consistent comparison, the common-image analysis uses the intersection of 264 validation images.

## 4.3. Geometric error statistics

Results obtained from the common-image comparison:

| Experiment | N | Pos. Mean (m) | Pos. Median (m) | Pos. Std (m) | Ori. Mean (°) | Ori. Median (°) | Ori. Std (°) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 264 | 0.5920 | 0.5521 | 0.2958 | 17.4570 | 9.2569 | 29.8389 |
| 500 | 264 | 0.6070 | 0.5322 | 0.3586 | 17.5994 | 9.5129 | 31.1374 |
| lr5e-5 | 264 | 0.6779 | 0.6026 | 0.3556 | 17.7895 | 10.3962 | 26.7518 |
| seed42 | 264 | 0.6846 | 0.5640 | 0.4792 | 18.2783 | 9.4849 | 31.0714 |
| skip20 | 264 | 0.6630 | 0.5986 | 0.3512 | 20.0015 | 9.9128 | 34.4004 |
| skip5 | 264 | 0.6823 | 0.6566 | 0.2815 | 19.7590 | 9.7984 | 32.5379 |
| wd1e-4 | 264 | **0.5575** | 0.5288 | **0.2552** | 18.6149 | 9.9205 | 31.5135 |
| wd1e-4_100 | 264 | 0.9430 | 0.8875 | 0.4080 | 24.5938 | 14.0831 | 33.7758 |
| wd1e-4_2000 | 264 | 0.6044 | 0.5581 | 0.3776 | **14.9419** | 8.7580 | **23.2373** |

## 4.4. Best results

| Metric | Experiment | Result |
|---|---|---:|
| Position mean | wd1e-4 | 0.5575 m |
| Position median | wd1e-4 | 0.5288 m |
| Position standard deviation | wd1e-4 | 0.2552 m |
| Orientation mean | wd1e-4_2000 | 14.9419° |
| Orientation median | wd1e-4_2000 | 8.7580° |
| Orientation standard deviation | wd1e-4_2000 | 23.2373° |

## 4.5. Observations

- `wd1e-4` achieves the lowest mean position error and position standard deviation.
- `wd1e-4_2000` achieves the lowest mean orientation error and orientation standard deviation.
- The extended training experiment improves the average orientation error compared with the original baseline.
- `skip5` and `skip20` do not improve the overall geometric performance.
- `seed42` exhibits a larger position error dispersion.
- `wd1e-4_100` performs considerably worse, although it was interrupted after only 27 epochs.

The best experiment according to the position mean selection criterion is `bebop_mapnet_wd1e-4`.

---

# 5. MapNet Experiments — v2_2 (W2C)

## 5.1. Training experiments

Five experiments contain evaluation artifacts:

1. `bebop_mapnet_baseline`
2. `bebop_mapnet_500`
3. `bebop_mapnet_lr5e-5`
4. `bebop_mapnet_wd1e-4`
5. `bebop_mapnet_wd1e-4_2000`

The smoke tests were excluded.

All five experiments were evaluated on the same 508 validation images.

## 5.2. Geometric error statistics

| Experiment | N | Pos. Mean (m) | Pos. Median (m) | Pos. Std (m) | Ori. Mean (°) | Ori. Median (°) | Ori. Std (°) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 508 | 0.4021 | 0.3391 | 0.2548 | 10.9574 | 5.8249 | 21.8068 |
| 500 | 508 | 0.3571 | 0.3085 | 0.2157 | 9.9699 | 5.1858 | 20.4842 |
| lr5e-5 | 508 | 0.4234 | 0.3655 | 0.2667 | 11.3278 | 6.2731 | 21.0704 |
| wd1e-4 | 508 | 0.4006 | 0.3415 | 0.2338 | 11.3753 | 6.2198 | 20.6327 |
| wd1e-4_2000 | 508 | **0.3477** | **0.2948** | 0.2267 | **8.3944** | **3.9335** | **15.1640** |

## 5.3. Best results

| Metric | Experiment | Result |
|---|---|---:|
| Position mean | wd1e-4_2000 | 0.3477 m |
| Position median | wd1e-4_2000 | 0.2948 m |
| Position standard deviation | 500 | 0.2157 m |
| Orientation mean | wd1e-4_2000 | 8.3944° |
| Orientation median | wd1e-4_2000 | 3.9335° |
| Orientation standard deviation | wd1e-4_2000 | 15.1640° |

Additional evaluation metrics:

| Experiment | Position RMSE (m) | Position P95 (m) | Orientation P95 (°) |
|---|---:|---:|---:|
| baseline | 0.4760 | 0.9329 | 24.4409 |
| 500 | 0.4172 | **0.7831** | 27.3341 |
| lr5e-5 | 0.5004 | 0.9433 | 34.4832 |
| wd1e-4 | 0.4638 | 0.8714 | 26.9230 |
| wd1e-4_2000 | **0.4151** | 0.7985 | 28.2830 |

## 5.4. Observations

- `wd1e-4_2000` achieves the lowest mean position error, position RMSE and mean orientation error.
- It also achieves the lowest median orientation error and orientation standard deviation.
- `500` achieves the lowest position standard deviation and position P95.
- The longer training configuration combined with weight decay produces the strongest overall results in terms of average geometric errors.
- `lr5e-5` presents the highest mean position error and position RMSE.
- The results indicate that longer training can be beneficial for this dataset, although this effect should not be generalized without further experiments.

The best experiment according to mean position error is `bebop_mapnet_wd1e-4_2000`.

---

# 6. MapNet Experiments — v2_3 (C2W)

## 6.1. Training experiments

Five experiments contain evaluation artifacts:

1. `bebop_mapnet_baseline`
2. `bebop_mapnet_500`
3. `bebop_mapnet_lr5e-5`
4. `bebop_mapnet_wd1e-4`
5. `bebop_mapnet_wd1e-4_2000`

Smoke tests were excluded.

All five experiments were evaluated on the same 508 validation images.

## 6.2. Geometric error statistics

| Experiment | N | Pos. Mean (m) | Pos. Median (m) | Pos. Std (m) | Ori. Mean (°) | Ori. Median (°) | Ori. Std (°) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | 508 | **0.3322** | **0.2744** | 0.2260 | **10.9258** | **5.2269** | 23.1161 |
| baseline | 508 | 0.3475 | 0.2853 | 0.2269 | 12.8885 | 6.5122 | 24.3845 |
| lr5e-5 | 508 | 0.3769 | 0.3105 | 0.2363 | 12.7299 | 6.4908 | 25.1874 |
| wd1e-4 | 508 | 0.3681 | 0.3140 | 0.2273 | 12.0160 | 6.8710 | 20.3835 |
| wd1e-4_2000 | 508 | 0.3500 | 0.2949 | 0.2275 | 12.4757 | 7.2435 | 21.2903 |

## 6.3. Best results

| Metric | Experiment | Result |
|---|---|---:|
| Position mean | 500 | 0.3322 m |
| Position median | 500 | 0.2744 m |
| Position standard deviation | 500 | 0.2260 m |
| Orientation mean | 500 | 10.9258° |
| Orientation median | 500 | 5.2269° |
| Orientation standard deviation | wd1e-4 | 20.3835° |

Additional evaluation metrics:

| Experiment | Position RMSE (m) | Position P95 (m) | Orientation P95 (°) |
|---|---:|---:|---:|
| baseline | 0.4150 | **0.8006** | 45.7472 |
| 500 | **0.4018** | 0.8283 | **28.5743** |
| lr5e-5 | 0.4449 | 0.8332 | 36.3677 |
| wd1e-4 | 0.4326 | 0.8391 | 34.3833 |
| wd1e-4_2000 | 0.4468 | 0.8969 | 43.8819 |

## 6.4. Observations

- `500` achieves the lowest mean position error and position RMSE.
- It also achieves the lowest mean and median orientation errors.
- `baseline` achieves the lowest position P95.
- `wd1e-4` achieves the lowest orientation standard deviation.
- `lr5e-5` presents relatively high position errors.
- `wd1e-4_2000` does not improve the geometric performance compared with `500`.

Unlike v2_2, extending training to 2,000 epochs does not provide an improvement over the 500-epoch configuration.

The best experiment according to mean position error is `bebop_mapnet_500`.

---

# 7. MapNet Experiments — v3_1 (C2W)

## 7.1. Training experiments

Four valid training runs were identified:

1. `bebop_mapnet_50`
2. `bebop_mapnet_100`
3. `bebop_mapnet_baseline`
4. `bebop_mapnet_wd1e-4`

The smoke tests and queue control experiments were excluded.

The main training characteristics are:

| Experiment | Training epochs | Validation epochs | Best validation loss | Best epoch | Checkpoints |
|---|---:|---:|---:|---:|---:|
| 50 | 50 | 50 | 0.749364 | 46 | 6 |
| 100 | 100 | 100 | 0.701169 | 99 | 11 |
| baseline | 300 | 300 | 0.672389 | 264 | 31 |
| wd1e-4 | 213 | 213 | 0.701356 | 154 | 22 |

All four experiments contain evaluation artifacts and were evaluated on the same 1,553 validation images.

## 7.2. Geometric error statistics

| Experiment | N | Pos. Mean (m) | Pos. Median (m) | Pos. Std (m) | Ori. Mean (°) | Ori. Median (°) | Ori. Std (°) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1553 | 0.3958 | 0.3734 | 0.1802 | 14.3697 | 8.2245 | 25.4038 |
| 50 | 1553 | 0.4293 | 0.4005 | 0.1922 | 16.0394 | 8.8295 | 27.9054 |
| baseline | 1553 | **0.3773** | **0.3486** | 0.1802 | **12.8874** | 7.1065 | **22.3480** |
| wd1e-4 | 1553 | 0.3881 | 0.3594 | **0.1797** | 13.6038 | **7.2371** | 24.1784 |

## 7.3. Best results

| Metric | Experiment | Result |
|---|---|---:|
| Position mean | baseline | 0.3773 m |
| Position median | baseline | 0.3486 m |
| Position standard deviation | wd1e-4 | 0.1797 m |
| Orientation mean | baseline | 12.8874° |
| Orientation median | baseline | 7.1065° |
| Orientation standard deviation | baseline | 22.3480° |

Additional evaluation metrics for the selected model:

| Metric | Result |
|---|---:|
| Position RMSE | 0.4182 m |
| Position P95 | 0.7242 m |
| Orientation P95 | 39.1091° |

## 7.4. Historical checkpoint evaluation

The v3_1 analysis also includes historical checkpoint evaluations.

The analysis generated the following plots:

- Training and validation loss evolution.
- Checkpoint timeline.
- Position error comparison.
- Orientation error comparison.
- Position and orientation error distributions.
- Position error versus epoch.
- Orientation error versus epoch.
- Combined pose error evolution.
- 3D position error vectors.

These plots allow the geometric performance of the model to be studied throughout training rather than relying exclusively on the final checkpoint.

The historical checkpoint results should be interpreted separately from the final cross-experiment comparison.

## 7.5. Observations

- `baseline` achieves the lowest mean position error and mean orientation error.
- It also achieves the lowest median position error.
- `wd1e-4` achieves the lowest position standard deviation.
- `100` improves over `50` in both mean position and mean orientation error.
- The baseline configuration achieves better average geometric performance than the shorter training experiments.
- The best validation loss is obtained at epoch 264 for baseline, but this does not necessarily imply that the same checkpoint minimizes every geometric error metric.

The best experiment according to mean position error is `bebop_mapnet_baseline`.

The results show that the higher image extraction frequency used in v3_1 can support substantially improved position estimation compared with the original v2_0 dataset.

However, this observation should not be interpreted as an isolated effect of frame rate because the pose representation and preprocessing pipeline also differ.

---

# 8. Cross-Version Comparison

The `compare_best_scenes.py` analysis automatically selects the experiment with the lowest mean position error within each dataset version.

The selection criterion is:

`position_mean_m`

The resulting models are:

| Dataset version | Selected experiment |
|---|---|
| v2_0 | bebop_mapnet_wd1e-4 |
| v2_2 | bebop_mapnet_wd1e-4_2000 |
| v2_3 | bebop_mapnet_500 |
| v3_1 | bebop_mapnet_baseline |

## 8.1. Best model comparison

| Version | Experiment | N | Pos. Mean (m) | Pos. Median (m) | Pos. Std (m) | Pos. RMSE (m) | Pos. P95 (m) | Ori. Mean (°) | Ori. Median (°) | Ori. Std (°) | Ori. P95 (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2_0 | wd1e-4 | 264 | 0.5575 | 0.5288 | 0.2552 | 0.6131 | 1.0379 | 18.6149 | 9.9205 | 31.5135 | 106.1070 |
| v2_2 | wd1e-4_2000 | 508 | 0.3477 | 0.2948 | 0.2267 | 0.4151 | 0.7985 | **8.3944** | **3.9335** | 15.1640 | 28.2830 |
| v2_3 | 500 | 508 | **0.3322** | **0.2744** | 0.2260 | **0.4018** | 0.8283 | 10.9258 | 5.2269 | 23.1161 | 28.5743 |
| v3_1 | baseline | 1553 | 0.3773 | 0.3486 | **0.1802** | 0.4182 | **0.7242** | 12.8874 | 7.1065 | **22.3480** | **39.1091** |

Position errors are expressed in meters and orientation errors in degrees.

## 8.2. Interpretation of the results

The cross-version comparison reveals several important observations.

### v2_0 versus v2_2

The expansion from five to sixteen videos is accompanied by a reduction in the mean position error:

- v2_0: 0.5575 m.
- v2_2: 0.3477 m.

The mean orientation error also decreases:

- v2_0: 18.6149°.
- v2_2: 8.3944°.

These results are consistent with the possibility that the additional videos provide greater trajectory and visual diversity.

However, the comparison does not isolate the effect of adding eleven videos because the dataset composition and pose representation must also be considered.

### v2_2 versus v2_3

Both versions use the same sixteen videos and the same extraction frequency.

Their main distinction is the pose representation:

- v2_2: W2C.
- v2_3: C2W.

The best position mean errors are:

- v2_2: 0.3477 m.
- v2_3: 0.3322 m.

The best orientation mean errors are:

- v2_2: 8.3944°.
- v2_3: 10.9258°.

Therefore:

- v2_3 achieves a lower mean position error and position RMSE.
- v2_2 achieves a lower mean orientation error.
- Their position P95 values are relatively close.
- Their orientation P95 values are also similar.

These results indicate that the pose representation can influence the geometric performance of MapNet, although additional controlled experiments are required to establish the effect independently.

### v2_0 versus v3_1

Both versions use the same original five videos.

The main differences are:

- v2_0 uses 2 FPS.
- v3_1 uses 15 FPS.
- v2_0 uses W2C.
- v3_1 uses C2W.

The selected models achieve:

| Metric | v2_0 | v3_1 |
|---|---:|---:|
| Position mean | 0.5575 m | 0.3773 m |
| Position RMSE | 0.6131 m | 0.4182 m |
| Position P95 | 1.0379 m | 0.7242 m |
| Orientation mean | 18.6149° | 12.8874° |
| Orientation P95 | 106.1070° | 39.1091° |

v3_1 presents lower errors across all the reported metrics.

This suggests that the denser image extraction may provide useful additional information for learning the drone's visual motion and pose.

Nevertheless, the comparison is not a controlled experiment of frame rate alone because the pose representation also changes.

### v3_1 compared with v2_2 and v2_3

v3_1 uses fewer videos than v2_2 and v2_3, but provides a substantially larger validation set.

Its position mean error is:

- v2_2: 0.3477 m.
- v2_3: 0.3322 m.
- v3_1: 0.3773 m.

Although v3_1 does not achieve the lowest mean position error, its position P95 is 0.7242 m, lower than the values obtained in both v2_2 and v2_3.

Its position standard deviation is also the lowest among the selected models.

This indicates a more concentrated distribution of position errors in v3_1, although its mean error remains slightly higher.

For orientation, v2_2 continues to achieve the lowest mean angular error.

---

# 9. Overall Findings

The results obtained from the four dataset versions highlight the relationship between dataset composition, image sampling frequency and geometric pose estimation performance.

The main findings are:

1. Increasing the number of videos from five to sixteen is associated with a substantial improvement in the mean position and orientation errors between v2_0 and v2_2.

2. Using the same sixteen videos, v2_2 and v2_3 produce different geometric results under W2C and C2W representations.

3. The v2_3 configuration achieves the lowest position mean and position RMSE among the selected models.

4. The v2_2 configuration achieves the lowest orientation mean and orientation median.

5. Increasing the extraction frequency from 2 FPS to 15 FPS in v3_1 produces a denser dataset and substantially improves the results compared with v2_0.

6. v3_1 achieves the lowest position standard deviation and position P95 among the selected models.

7. The best validation loss does not necessarily correspond to the best geometric position and orientation errors.

8. The performance of MapNet depends not only on the training configuration but also on the dataset composition, image distribution and pose representation.

---

# 10. Limitations and Considerations

Several considerations must be taken into account when interpreting the results.

## 10.1. Different validation sizes

The four dataset versions do not use identical validation sets.

The evaluations include:

- v2_0: 264 common images.
- v2_2: 508 common images.
- v2_3: 508 common images.
- v3_1: 1,553 common images.

Consequently, the cross-version comparison represents the best available results for each dataset rather than a controlled evaluation on an identical set of images.

## 10.2. Temporal correlation

The v3_1 dataset uses 15 FPS instead of 2 FPS.

This provides more images per trajectory but also increases the temporal correlation between consecutive frames.

Therefore, the larger number of images should not automatically be interpreted as an equivalent increase in independent training information.

## 10.3. Pose representation

The versions use different pose conventions:

- v2_0: W2C during training, with subsequent conversion for the reported evaluation.
- v2_2: W2C.
- v2_3: C2W.
- v3_1: C2W.

The transformations and coordinate conventions must remain consistent throughout training, inference and evaluation.

The reported cross-version results should therefore not be interpreted as a definitive comparison of W2C and C2W.

## 10.4. Validation metrics versus geometric errors

The best validation loss is an optimization criterion.

It does not necessarily identify the checkpoint with the lowest geometric position or orientation error.

For this reason, the model selection in the cross-version comparison is based on `position_mean_m`, rather than `best val_loss`.

## 10.5. Training variability

The current comparison includes different training configurations, but it does not provide a systematic evaluation over multiple random seeds for every version.

Further experiments are required to quantify the reproducibility and statistical variability of the results.

---

# 11. Pending Work and Future Experiments

The following tasks are proposed to continue the MapNet analysis:

1. Perform a controlled comparison between 2 FPS and 15 FPS using the same five videos, preprocessing pipeline and pose representation.

2. Evaluate W2C and C2W using identical videos, image splits and training configurations.

3. Investigate the effect of adding the eleven videos introduced in v2_2.

4. Compare models using an identical set of validation images across dataset versions, where possible.

5. Evaluate the best checkpoints on an independent test split.

6. Analyze position and orientation errors separately for each video sequence.

7. Investigate the higher orientation errors observed in some sequences.

8. Perform additional training runs with different random seeds to evaluate model stability.

9. Analyze historical checkpoints to understand how geometric errors evolve throughout training.

10. Investigate whether the minimum validation loss correlates with the minimum geometric position and orientation errors.

11. Analyze the effect of temporal redundancy introduced by the 15 FPS extraction frequency.

12. Evaluate whether additional training data improves generalization to unseen trajectories.

---

# 12. Conclusions

Four versions of the Parrot Bebop dataset have been evaluated using the MapNet architecture.

The experiments investigated changes in video quantity, image extraction frequency, pose representation and training configurations.

The results show that the dataset expansion from five to sixteen videos is associated with substantial improvements in geometric pose estimation.

The v2_2 and v2_3 versions achieve the lowest average position and orientation errors among the experiments conducted with the sixteen-video dataset.

The v2_3 model, trained using the `500` configuration, achieves the lowest mean position error of **0.3322 m** and the lowest position RMSE of **0.4018 m**.

The v2_2 model, trained using `wd1e-4_2000`, achieves the lowest mean orientation error of **8.3944°**.

The v3_1 dataset demonstrates that increasing the image extraction frequency from 2 FPS to 15 FPS can provide useful additional visual information, even when using the original five videos.

Its selected baseline model achieves a mean position error of **0.3773 m**, a position RMSE of **0.4182 m** and a mean orientation error of **12.8874°**.

Furthermore, v3_1 achieves the lowest position error standard deviation and position P95 among the selected models.

These results suggest that increasing the temporal sampling density can be beneficial for visual pose estimation, although a controlled experiment is necessary to isolate this effect from the changes in pose representation.

Overall, the current experiments demonstrate that MapNet can estimate the 6-DoF pose of the Parrot Bebop with sub-meter average position errors across the four dataset versions.

The next stage should focus on controlled dataset comparisons, independent test evaluation, sequence-level error analysis and the investigation of generalization to unseen drone trajectories.

## Best Results Achieved

| Metric | Version | Experiment | Result |
|---|---|---|---:|
| Lowest position mean | v2_3 | bebop_mapnet_500 | **0.3322 m** |
| Lowest position RMSE | v2_3 | bebop_mapnet_500 | **0.4018 m** |
| Lowest position P95 | v3_1 | bebop_mapnet_baseline | **0.7242 m** |
| Lowest position standard deviation | v3_1 | bebop_mapnet_baseline | **0.1802 m** |
| Lowest orientation mean | v2_2 | bebop_mapnet_wd1e-4_2000 | **8.3944°** |
| Lowest orientation median | v2_2 | bebop_mapnet_wd1e-4_2000 | **3.9335°** |
| Lowest orientation standard deviation | v2_2 | bebop_mapnet_wd1e-4_2000 | **15.1640°** |
| Lowest orientation P95 | v2_2 | bebop_mapnet_baseline | **24.4409°** |

All results correspond to MapNet experiments using the respective validation sets described in this document.


## Comparación entre arquitecturas: ResNet-18 y MapNet en v2_0

### 1. Objetivo

Además de comparar los experimentos realizados con MapNet, se incorporan los resultados de los entrenamientos iniciales con ResNet-18 utilizando la versión v2_0 del dataset Bebop.

El objetivo es establecer una referencia de desempeño entre ambas arquitecturas para la estimación monocular de pose 6-DoF.

### 2. Resultados de ResNet-18

Se analizaron 13 entrenamientos de ResNet-18, excluyendo el experimento E02. La comparación considera el error medio, la mediana y la desviación estándar de los errores de posición y orientación.

| Experimento | Error medio posición (m) | Mediana posición (m) | Desv. est. posición (m) | Error medio orientación (°) | Mediana orientación (°) | Desv. est. orientación (°) |
|---|---:|---:|---:|---:|---:|---:|
| run_01 | 0.8727 | 0.8727 | 0.0285 | 27.1847 | 27.1847 | 2.1930 |
| run_03 | 0.4960 | 0.4814 | 0.0619 | 14.4174 | 13.9749 | 3.3635 |
| run_04 | 0.5516 | 0.5442 | 0.0515 | 14.3406 | 14.5832 | 3.2115 |
| run_05 | 0.5887 | 0.5649 | 0.0762 | 17.1386 | 15.2136 | 3.8575 |
| run_06 | 0.6035 | 0.5752 | 0.1118 | 19.9453 | 19.2401 | 3.6022 |
| run_07 | 0.6417 | 0.6154 | 0.1078 | 17.0308 | 16.3984 | 3.3332 |
| run_08 | 0.4670 | 0.4646 | 0.0529 | 12.5000 | 11.7591 | 2.5643 |
| run_09 | 0.4764 | 0.4648 | 0.0433 | 12.0379 | 11.1818 | 2.9305 |
| run_10 | **0.4503** | 0.4424 | **0.0393** | 11.4951 | 10.7265 | 2.4166 |
| run_11 | 0.4647 | 0.4452 | 0.0579 | 13.2101 | 10.5759 | 5.4605 |
| run_12 | 0.6289 | 0.6289 | 0.0165 | 19.1843 | 19.1843 | 2.7312 |
| run_13 | 0.4560 | 0.4347 | 0.0505 | 11.4976 | 10.7343 | 2.3127 |
| run_14 | 0.4573 | **0.4368** | 0.0644 | **10.8668** | **9.7482** | 2.9111 |

### 3. Mejores resultados de ResNet-18

Considerando el error medio de posición como criterio principal:

- **run_10:** obtuvo el menor error medio de posición, de 0.4503 m, con una desviación estándar de 0.0393 m.
- **run_14:** obtuvo el menor error medio de orientación, de 10.8668°, y la menor mediana de orientación, de 9.7482°.
- **run_13:** presentó un desempeño equilibrado, con 0.4560 m de error medio de posición y 11.4976° de error medio de orientación.

Los resultados muestran que los entrenamientos más largos y algunas modificaciones en la configuración permitieron mejorar considerablemente el desempeño respecto a los primeros experimentos.

### 4. Comparación con MapNet

Para la comparación entre arquitecturas se selecciona el mejor experimento de cada una según el error medio de posición.

| Arquitectura | Experimento seleccionado | Imágenes evaluadas | Error medio posición (m) | Mediana posición (m) | Desv. est. posición (m) | Error medio orientación (°) | Mediana orientación (°) | Desv. est. orientación (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | run_10 | Por confirmar | 0.4503 | 0.4424 | 0.0393 | 11.4951 | 10.7265 | 2.4166 |
| MapNet | wd1e-4 | 264 | 0.5575 | 0.5288 | 0.2552 | 18.6149 | 9.9205 | 31.5135 |

De acuerdo con estos resultados, ResNet-18 presenta un menor error medio de posición y orientación que el experimento seleccionado de MapNet. En términos relativos, la reducción del error medio es aproximadamente del 19.2 % en posición y del 38.2 % en orientación.

Sin embargo, esta comparación debe interpretarse con precaución hasta confirmar que ambas arquitecturas fueron evaluadas sobre exactamente las mismas imágenes, con las mismas etiquetas, convenciones de pose y procedimiento de evaluación.

### 5. Consideraciones

- Los resultados de ResNet-18 corresponden exclusivamente a la versión v2_0 del dataset.
- Los experimentos no necesariamente utilizaron la misma configuración de entrenamiento; por tanto, la comparación representa el desempeño de los experimentos realizados y no una comparación aislada de arquitecturas bajo condiciones idénticas.
- La selección de los mejores modelos se realiza utilizando el error medio de posición como criterio principal.
- El error de orientación también debe considerarse, especialmente porque la desviación estándar de MapNet es considerablemente mayor en los resultados seleccionados.
- Para una comparación rigurosa entre arquitecturas, es necesario verificar que las métricas correspondan al mismo conjunto de imágenes de evaluación.