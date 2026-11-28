# Bebop Dataset Workflow with MapNet

This document describes the workflow used to prepare, validate, train, evaluate, and analyze MapNet models using the Parrot Bebop 2 dataset.

It is intended to serve as a practical and reproducible guide for working with new dataset versions and conducting experiments in the GeoMapNet repository.

## 1. Environment and Repository

The experiments are conducted in the following environment:

| Component | Configuration |
|---|---|
| Repository | `/data/research/mapnet` |
| Conda environment | `mapnet-py311` |
| Dataset source | `/data/research/bebop_raw/` |
| Prepared dataset | `/data/research/bebop_data/` |
| GPU | NVIDIA RTX 3500 Ada, 12 GB VRAM |
| Framework | PyTorch |
| Dataset | Parrot Bebop 2 |

Activate the environment and move to the repository root:

```bash
conda activate mapnet-py311
cd /data/research/mapnet
```

## 2. Dataset Preparation

Each dataset version must be stored in the raw dataset directory before being processed.

### 2.1. Copy the raw dataset

For example, to prepare version `v3_1`, copy its source files into:

```text
/data/research/bebop_raw/v3_1/
```

The raw dataset contains the extracted images, pose information, and reference data required by the preparation pipeline.

### 2.2. Register the new version

Before executing the preparation script, add the new dataset version to:

```text
src/data/prepare_bebop.py
```

Update the version configuration and sequence definitions according to the corresponding raw dataset structure.

Make sure that the training and test sequences are correctly identified.

### 2.3. Execute dataset preparation

Run:

```bash
python src/data/prepare_bebop.py --version v3_1
```

The prepared dataset is generated under:

```text
/data/research/bebop_data/v3_1/
```

The preparation pipeline converts the source pose information into the format expected by MapNet, generates the dataset splits, and calculates the image and pose statistics.

The pose files use camera-to-world (C2W) transformations. The position and quaternion information from the source dataset are converted into 3 × 4 pose matrices.

## 2.4. Dataset Statistics

The following table summarizes the main statistics of the two relevant Bebop dataset versions.

### Dataset comparison

| Metric | v2_3 | v3_1 |
|---|---:|---:|
| Training images | 1,497 | 4,703 |
| Test images | 588 | 1,573 |
| Total images | 2,085 | 6,276 |
| Training sequences | 12 | 4 |
| Test sequences | 4 | 1 |
| Pose convention | CTW | C2W |

**Version v2_3** is the main reference version for the MapNet experiments conducted so far, as it produced the best experimental results among the evaluated configurations.

**Version v3_1** is a newer dataset version with a larger number of images and an updated dataset preparation and validation pipeline.

### v2_3 — Main experimental reference

Pose statistics calculated from the training split:

```python
mean_Cw = [1.36530554, -1.11923369, 0.82422503]
std_Cw  = [0.94049922, 0.88120919, 0.49330243]
```

Dataset split:

| Split | Images |
|---|---:|
| Training | 1,497 |
| Test | 588 |
| **Total** | **2,085** |

### v3_1 — Current dataset version

The source pose file contains 6,291 records. The difference between the source records and the normal dataset splits corresponds to the 15 reference images, which are excluded from training and test.

Training sequences:

| Sequence | Images |
|---|---:|
| `bebop_002_train` | 798 |
| `bebop_003_train` | 1,102 |
| `bebop_004_train` | 1,272 |
| `bebop_005_train` | 1,531 |
| **Total** | **4,703** |

Test sequence:

| Sequence | Images |
|---|---:|
| `bebop_001_val` | 1,573 |

Image statistics:

```python
RGB mean = [0.51122622, 0.48646337, 0.45341412]
RGB std  = [0.20117464, 0.20696899, 0.21118304]
```

Training pose statistics:

```python
mean_Cw = [1.52137888, -1.14690507, 0.87020974]
std_Cw  = [1.11449247, 0.93114703, 0.57947154]
```

Pose statistics are calculated using the training split.

## 3. Dataset Validation

After preparing a new dataset version, validate the coordinate convention and dataset structure before starting any training.

### 3.1. Verify the C2W pipeline

Run:

```bash
python src/tests/verify_c2w_mapnet_pipeline.py --versions v3_1
```

This test verifies the consistency of the coordinate transformations throughout the pipeline, including:

- Source pose information.
- Pose matrix generation.
- Camera-to-world (C2W) convention.
- FLU coordinate system.
- Reference image exclusion.
- Dataset loading and pose conversion.

For `v3_1`, the validation produced:

| Result | Count |
|---|---:|
| PASS | 54 |
| FAIL | 0 |
| WARN | 0 |

The generated pose matrices matched the expected C2W transformations, with a maximum position error of approximately `8.3e-13 m` and an angular error of approximately `0.000068°`.

The test also confirmed that the W2C convention was not accepted as the expected convention.

### 3.2. Run dataset tests

Execute:

```bash
python src/tests/test_bebop.py --scene v3_1
```

This test checks:

- Dataset loading.
- Training and test split sizes.
- Pose matrix validity.
- Rotation matrix orthogonality.
- Shared dataset statistics.
- Compatibility with the MapNet data loader.

### 3.3. Run integration tests

Before training, run the integration test with the configuration that will be used for the experiment:

```bash
python src/tests/test_bebop.py \
    --scene v3_1 \
    --integration \
    --config configs/Bebop/v3_1/bebop_mapnet_baseline.ini
```

The integration test checks the complete data and model pipeline, including:

- Multi-frame input generation.
- Batch construction.
- Image and pose tensor dimensions.
- MapNet forward pass.
- Loss calculation.
- Backpropagation.
- Validation pass.

For the `v3_1` baseline configuration, the integration test successfully processed the dataset using a ResNet34-based MapNet model.

## 4. Training Configuration

Each MapNet experiment must have its own configuration file (`.ini`), which defines the training parameters, optimization settings, logging options, and model hyperparameters.

Configuration files are stored in:

```text
configs/Bebop/<version>/
```

For example:

```text
configs/Bebop/v3_1/
├── bebop_mapnet_baseline.ini
├── bebop_mapnet_50.ini
└── ...
```

### 4.1. Configuration file structure

A typical MapNet configuration file follows this structure:

```ini
[training]
n_epochs = 500
batch_size = 20
do_val = yes
seed = 7
shuffle = yes
num_workers = 4
snapshot = 10
val_freq = 1
max_grad_norm = 0

[optimization]
opt = adam
lr = 1e-4
weight_decay = 0.0005

[logging]
visdom = no
print_freq = 20

[hyperparameters]
beta = -3.0
gamma = -3.0
dropout = 0.5
skip = 10
variable_skip = no
real = no
steps = 3
color_jitter = 0.0
```

### 4.2. Parameter descriptions

**Training section**

| Parameter | Description |
|---|---|
| `n_epochs` | Total number of training epochs. |
| `batch_size` | Number of training samples per batch. |
| `do_val` | Enables validation during training. |
| `seed` | Random seed for reproducibility. |
| `shuffle` | Shuffles training samples. |
| `num_workers` | Number of data-loading worker processes. |
| `snapshot` | Interval for saving training checkpoints. |
| `val_freq` | Validation frequency in epochs. |
| `max_grad_norm` | Maximum gradient norm for gradient clipping. A value of `0` disables clipping. |

**Optimization section**

| Parameter | Description |
|---|---|
| `opt` | Optimizer used during training. |
| `lr` | Initial learning rate. |
| `weight_decay` | Weight decay regularization coefficient. |

**Logging section**

| Parameter | Description |
|---|---|
| `visdom` | Enables or disables Visdom visualization. |
| `print_freq` | Frequency of training progress messages. |

**Hyperparameters section**

| Parameter | Description |
|---|---|
| `beta` | Initial weighting parameter for the position uncertainty loss. |
| `gamma` | Initial weighting parameter for the orientation uncertainty loss. |
| `dropout` | Dropout probability. |
| `skip` | Frame interval used when generating temporal clips. |
| `variable_skip` | Enables variable temporal frame intervals. |
| `real` | Dataset/model-specific configuration flag. |
| `steps` | Number of frames included in each temporal sample. |
| `color_jitter` | Color augmentation intensity. |

The exact interpretation of configuration parameters depends on their implementation in the repository. Refer to the training and data-loading code when modifying parameters.

### 4.3. Temporal input configuration

MapNet supports multiple images per sample.

For example:

```ini
steps = 3
skip = 10
variable_skip = no
```

This configuration generates three-frame clips:

```text
[I(t-10), I(t), I(t+10)]
```

The central frame is used for the corresponding pose prediction during evaluation.

The temporal configuration must remain consistent when comparing experiments.

### 4.4. Experiment organization

Each experiment should have its own configuration file and output directory.

For example:

```text
Configuration:
configs/Bebop/v3_1/bebop_mapnet_baseline.ini

Experiment outputs:
experiments/Bebop/v3_1/bebop_mapnet_baseline/
```

This organization keeps training configurations, checkpoints, and experiment results associated with the correct dataset version.

## 5. Smoke Tests

Before launching a full experiment, perform a short training run to verify that the configuration and pipeline work correctly.

A smoke test is intended to identify implementation or configuration problems, not to measure final model performance.

For example, a smoke experiment can be trained and evaluated using a dedicated configuration and experiment directory.

The resulting metrics should not be interpreted as representative final model performance.

## 6. Training Experiments

Once dataset validation and integration tests pass, launch the desired training experiment.

For example:

```bash
python geomapnet/scripts/train.py \
    --dataset Bebop \
    --scene v3_1 \
    --model mapnet \
    --config_file configs/Bebop/v3_1/bebop_mapnet_baseline.ini
```

Training logs and checkpoints are stored in the experiment output directory.

A typical experiment directory contains:

```text
experiments/Bebop/v3_1/bebop_mapnet_baseline/
├── best_model.pth.tar
├── checkpoint_*.pth.tar
└── ...
```

The exact output files depend on the training configuration and repository implementation.

## 7. Running Consecutive Experiments

For overnight experiments or multiple configurations, use the campaign launcher:

```bash
conda activate mapnet-py311
cd /data/research/mapnet

LAUNCH_LOG="scripts/logs/queue_launcher_$(date +%Y%m%d_%H%M%S).log"

nohup bash scripts/run_bebop_v3_1_queue.sh \
    > "$LAUNCH_LOG" 2>&1 < /dev/null &

QUEUE_PID=$!

echo "$QUEUE_PID" > scripts/logs/bebop_v3_1_queue.pid

echo "Queue PID: $QUEUE_PID"
echo "Launcher log: $LAUNCH_LOG"
```

The launcher executes the experiments sequentially according to the configurations defined in the script.

### 7.1. Monitor the campaign

Find the latest campaign directory:

```bash
LATEST=$(ls -td scripts/logs/bebop_v3_1_campaign_* | head -n 1)
```

Follow the campaign log:

```bash
tail -f "$LATEST/campaign.log"
```

To inspect an individual experiment:

```bash
tail -n 20 "$LATEST/bebop_mapnet_baseline.log"
```

To inspect the launcher log:

```bash
tail -n 40 "$(ls -t scripts/logs/queue_launcher_*.log | head -n 1)"
```

## 8. Model Evaluation

After training, evaluate an individual experiment using its best checkpoint.

Example:

```bash
python geomapnet/scripts/eval.py \
    --dataset Bebop \
    --scene v3_1 \
    --model mapnet \
    --weights experiments/Bebop/v3_1/bebop_mapnet_baseline/best_model.pth.tar \
    --config_file configs/Bebop/v3_1/bebop_mapnet_baseline.ini \
    --val \
    --eval_name bebop_mapnet_baseline
```

The evaluation process calculates position and orientation errors and stores the results in the evaluation directory.

The expected output location is:

```text
eval_results/Bebop/v3_1/
```

Each experiment should be evaluated using its corresponding configuration and checkpoint.

## 9. Batch Evaluation

When several experiments have been trained, they can be evaluated automatically using a Bash loop. This avoids executing the evaluation command manually for each experiment.

The script searches for all experiment directories within the selected dataset version, checks whether the required checkpoint and configuration files exist, and evaluates each valid experiment sequentially.

### 9.1. Evaluate all experiments automatically

From the repository root:

```bash
cd /data/research/mapnet
```

Execute:

```bash
for run_dir in experiments/Bebop/v2_0/*/; do
    run=$(basename "$run_dir")
    weights="$run_dir/best_model.pth.tar"
    config="configs/Bebop/v2_0/${run}.ini"

    if [[ ! -f "$weights" ]]; then
        echo "SKIP: No existe $weights"
        continue
    fi

    if [[ ! -f "$config" ]]; then
        echo "SKIP: No existe $config"
        continue
    fi

    echo "=========================================="
    echo "Evaluando: $run"
    echo "=========================================="

    MPLBACKEND=Agg python geomapnet/scripts/eval.py \
        --dataset Bebop \
        --scene v2_0 \
        --model mapnet \
        --weights "$weights" \
        --config_file "$config" \
        --val \
        --eval_name "$run"

    echo "Finalizada evaluación: $run"
done
```

### 9.2. Adapt the script to another dataset version

To evaluate experiments from another version, update the dataset version in the three corresponding paths and arguments.

For example, for `v3_1`:

```bash
for run_dir in experiments/Bebop/v3_1/*/; do
    run=$(basename "$run_dir")
    weights="$run_dir/best_model.pth.tar"
    config="configs/Bebop/v3_1/${run}.ini"

    if [[ ! -f "$weights" ]]; then
        echo "SKIP: No existe $weights"
        continue
    fi

    if [[ ! -f "$config" ]]; then
        echo "SKIP: No existe $config"
        continue
    fi

    echo "=========================================="
    echo "Evaluando: $run"
    echo "=========================================="

    MPLBACKEND=Agg python geomapnet/scripts/eval.py \
        --dataset Bebop \
        --scene v3_1 \
        --model mapnet \
        --weights "$weights" \
        --config_file "$config" \
        --val \
        --eval_name "$run"

    echo "Finalizada evaluación: $run"
done
```

### 9.3. Directory conventions

The script assumes that each experiment follows this directory structure:

```text
Configuration:
configs/Bebop/<version>/<experiment_name>.ini

Checkpoint:
experiments/Bebop/<version>/<experiment_name>/best_model.pth.tar
```

Evaluation results are saved under:

```text
eval_results/Bebop/<version>/<experiment_name>/
```

The `MPLBACKEND=Agg` environment variable allows Matplotlib to generate plots without requiring a graphical interface, which is useful when running evaluations remotely or in the background.

**Important:** The script evaluates only experiments containing both `best_model.pth.tar` and their corresponding configuration file. Experiments missing either file are skipped automatically.

## 10. Visualization of Evaluation Results

Evaluation results can be visualized using the `view_mapnet_plot.py` script.

For example, to visualize the evaluation results of the `v2_3` baseline experiment:

```bash
python src/analysis/view_mapnet_plot.py \
    eval_results/Bebop/v2_3/bebop_mapnet_baseline/Bebop_v2_0_mapnet.pkl
```

An optional argument limits the number of points displayed:

```bash
--max-points 2000
```

### 10.1. Example visualization

The following figure shows an example of the visualization generated by the evaluation script for the `v2_3` baseline experiment.

![MapNet evaluation visualization — Bebop v2_3 baseline](images/Bebop_v2_3_mapnet_baseline.png)

Replace the example file path with the corresponding evaluation result when working with another experiment or dataset version.

**Figure interpretation:**

- **Green points:** Ground-truth camera positions obtained from the reference dataset.
- **Red points:** Camera positions predicted by the MapNet model.
- **Blue lines:** Connect each ground-truth position to its corresponding predicted position, illustrating the positional error for each sample.

The distance between a green point and its corresponding red point represents the position estimation error. Shorter lines indicate more accurate position predictions, while longer lines indicate larger errors.

## 11. Training Analysis

Use the analysis script to compare experiments and inspect their training behavior:

```bash
python src/analysis/analyze_mapnet_runs.py \
    --dataset Bebop \
    --scene v3_1
```

The analysis uses available training logs and evaluation results to generate comparison metrics, tables, and plots.

### 11.1. Checkpoint evaluation

To evaluate intermediate checkpoints:

```bash
python src/analysis/analyze_mapnet_runs.py \
    --dataset Bebop \
    --scene v2_3 \
    --evaluate-checkpoints \
    --checkpoint-stride 5
```

The checkpoint stride determines how frequently checkpoints are evaluated:

- `--checkpoint-stride 1`: evaluate every available checkpoint.
- `--checkpoint-stride 5`: evaluate every five checkpoints.

Checkpoint evaluation can be computationally expensive, especially when many checkpoints are available.

### 11.2. Analysis outputs

The generated analysis files are stored under:

```text
eval_results/Bebop/<version>/training_analysis/
```

Depending on the available experiment data, the analysis may include:

- Training and validation loss plots.
- Position error comparisons.
- Orientation error comparisons.
- Error statistics.
- Checkpoint comparisons.
- CSV files.
- Summary reports.

### 11.3. Best experiment comparison across dataset versions

To compare the best MapNet results obtained with different dataset versions, use:

```text
src/analysis/compare_best_scenes.py
```

This script is independent of `analyze_mapnet_runs.py` and uses existing evaluation results. It does not retrain models or evaluate checkpoints.

Its purpose is to identify and compare the best-performing experiment from each dataset version.

By default, the selection criterion is the lowest mean position error (`position_mean_m`).

The script also supports alternative selection criteria, such as:

- Mean position error.
- Median position error.
- Position RMSE.

This makes it possible to compare the best experiments according to different evaluation metrics.

**Important:** The selected experiment is the one with the best value according to the chosen criterion, not necessarily the experiment with the best performance across every metric.

Before comparing different dataset versions, ensure that their evaluation protocols, coordinate conventions, test data, and metrics are properly understood. Results obtained from different test sets should not automatically be interpreted as a direct measure of model improvement.

The comparison should report the selected experiment, dataset version, selection criterion, and corresponding evaluation metrics.


## 12. Related Documentation

Additional documentation is maintained separately according to its purpose. This keeps the main workflow focused on reproducible procedures while preserving experiment results, performance measurements, and development history.

### 12.1. Experimental results and analysis

| Document | Description |
|---|---|
| `MAPNET_TRAINING_SUMMARY.md` | Summary and comparison of MapNet training experiments, including relevant results and observations. |
| `Rendimiento_Prediccion_Mapnet.md` | Inference performance benchmarking, including GPU and CPU comparisons and latency measurements. |

### 12.2. Development history and technical references

| Document | Description |
|---|---|
| `Bitacora_adaptacion_dataset.md` | Historical record of the Bebop dataset adaptation process. |
| `Bitacora_get_coordenadas_test.md` | Development history of test coordinate and reference data preparation. |
| `Bitacora_Mapnet_7scenes.md` | Historical record of MapNet experiments using the 7-Scenes dataset. |
| `Bitacora_Port_MapNet.md` | Historical record of porting and adapting MapNet to the Bebop dataset. |

Development logs are maintained as historical references. Current operational procedures should be documented in this workflow guide rather than duplicated across multiple files.
---

## Notes

- Always validate a new dataset version before training.
- Confirm that the pose convention is C2W and that the coordinate system is consistent with the rest of the pipeline.
- Use training statistics for pose normalization.
- Keep configuration files and experiment outputs organized by dataset version.
- Use the same evaluation conditions when comparing experiments.
- Smoke-test results should not be treated as final model performance.
- Record the dataset version, configuration, checkpoint, and evaluation conditions for every reported result.