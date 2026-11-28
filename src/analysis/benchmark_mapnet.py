#!/usr/bin/env python3
"""
Benchmark de inferencia de MapNet para Parrot Bebop.

Mide:
  1) Inferencia pura: tensor ya preprocesado y residente en el dispositivo.
  2) Pipeline dataset->predicción: lectura/preprocesamiento del DataLoader,
     transferencia al dispositivo e inferencia.

IMPORTANTE:
- Cada muestra de MF es un clip de `steps` imágenes.
- Con steps=3 y skip=10, el clip de entrenamiento/evaluación es
  [t-10, t, t+10] y eval.py conserva la predicción central.
- Este benchmark mide clips por segundo, NO debe interpretarse directamente
  como FPS de imágenes de cámara.
- El pipeline usa el DataLoader del dataset, no incluye recepción Wi-Fi/ROS
  ni decodificación del stream real del Bebop.

Ejemplo:
python src/analysis/benchmark_mapnet.py \
  --scene v2_3 \
  --config_file configs/Bebop/v2_3/bebop_mapnet_wd1e-4_2000.ini \
  --weights experiments/Bebop/v2_3/bebop_mapnet_wd1e-4_2000/best_model.pth.tar

Ejecutar desde:
  /data/research/mapnet/
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms, models
import configparser

import sys
from pathlib import Path

# ============================================================
# Repository paths
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]  # /data/research/mapnet

GEOMAPNET_DIR = REPO_ROOT / "geomapnet"
GEOMAPNET_SCRIPTS_DIR = GEOMAPNET_DIR / "scripts"

# Permitir importar los módulos del proyecto
sys.path.insert(0, str(GEOMAPNET_DIR))
sys.path.insert(0, str(GEOMAPNET_SCRIPTS_DIR))

# Importar después de configurar sys.path
import set_paths
from models.posenet import PoseNet, MapNet
from common.train import load_state_dict
from common.pose_utils import calc_vos_safe
from dataset_loaders.composite import MF


DEFAULT_SCENE = "v2_3"

def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark de inferencia MapNet para Bebop."
    )
    parser.add_argument("--scene", default=DEFAULT_SCENE)
    parser.add_argument("--dataset", default="Bebop",
                        choices=("Bebop",))
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument(
        "--data-root",
        default=None,
        help="Raíz que contiene <scene>. Por defecto usa la ruta de eval.py."
    )
    parser.add_argument("--device", default="auto",
                        help="auto, cuda, cuda:0 o cpu")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Número de imágenes por clip. Si se omite, utiliza steps del config."
    )
    parser.add_argument("--output", default=None,
                        help="JSON de salida. Por defecto benchmark_results/...")
    return parser.parse_args()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize_times(times_seconds):
    values_ms = np.asarray(times_seconds, dtype=np.float64) * 1000.0
    mean_ms = float(np.mean(values_ms))
    median_ms = float(np.median(values_ms))
    p95_ms = float(np.percentile(values_ms, 95))
    p99_ms = float(np.percentile(values_ms, 99))
    max_ms = float(np.max(values_ms))

    return {
        "samples": int(len(values_ms)),
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "p99_ms": p99_ms,
        "max_ms": max_ms,
        "clips_per_second_mean_latency": 1000.0 / mean_ms,
        "clips_per_second_median_latency": 1000.0 / median_ms,
    }


def main():
    args = parse_args()

    if args.iterations <= 0:
        raise ValueError("--iterations debe ser mayor que cero.")
    if args.warmup < 0:
        raise ValueError("--warmup no puede ser negativo.")
    if args.num_workers < 0:
        raise ValueError("--num-workers no puede ser negativo.")

    config_path = Path(args.config_file).expanduser().resolve()
    weights_path = Path(args.weights).expanduser().resolve()

    if not config_path.is_file():
        raise FileNotFoundError("No existe config_file: {}".format(config_path))
    if not weights_path.is_file():
        raise FileNotFoundError("No existe checkpoint: {}".format(weights_path))

    settings = configparser.ConfigParser()
    settings.read(config_path)

    seed = settings.getint("training", "seed")
    config_steps = settings.getint("hyperparameters", "steps")
    num_steps = args.steps if args.steps is not None else config_steps

    if num_steps <= 0:
        raise ValueError("--steps debe ser mayor que cero.")
    skip = settings.getint("hyperparameters", "skip")
    real = settings.getboolean("hyperparameters", "real")
    variable_skip = settings.getboolean(
        "hyperparameters", "variable_skip"
    )
    dropout = settings.getfloat("hyperparameters", "dropout")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero torch.cuda.is_available() es False.")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Mantener las mismas opciones de precisión que eval.py.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    # Dataset path: misma ruta lógica que eval.py, que en esta instalación
    # puede ser un symlink hacia /data/research/bebop_data.
    if args.data_root:
        data_dir = Path(args.data_root).expanduser().resolve()
    else:
        data_dir = (
            GEOMAPNET_DIR / "data" / "deepslam_data" / "Bebop" / "bebop"
        )

    scene_dir = data_dir / args.scene
    if not scene_dir.is_dir():
        raise FileNotFoundError(
            "No existe el directorio de escena: {}\n"
            "Puedes especificar --data-root.".format(scene_dir)
        )

    stats = np.loadtxt(scene_dir / "stats.txt")
    pose_stats = np.loadtxt(scene_dir / "pose_stats.txt")
    if stats.shape != (2, 3):
        raise ValueError("stats.txt debe tener forma (2, 3).")
    if pose_stats.shape != (2, 3):
        raise ValueError("pose_stats.txt debe tener forma (2, 3).")

    data_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=stats[0], std=np.sqrt(stats[1]))
    ])
    target_transform = transforms.Lambda(
        lambda x: torch.from_numpy(x).float()
    )

    kwargs = dict(
        scene=args.scene,
        data_path=str(data_dir),
        train=False,
        transform=data_transform,
        target_transform=target_transform,
        seed=seed,
    )

    dataset = MF(
        dataset="Bebop",
        steps=num_steps,
        skip=skip,
        real=real,
        variable_skip=variable_skip,
        include_vos=False,
        vo_func=calc_vos_safe,
        no_duplicates=False,
        **kwargs
    )

    if len(dataset) == 0:
        raise RuntimeError("MF no generó clips para el split de evaluación.")

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    # Misma arquitectura y construcción de eval.py: ResNet34 + PoseNet + MapNet.
    feature_extractor = models.resnet34(weights=None)
    posenet = PoseNet(
        feature_extractor,
        droprate=dropout,
        pretrained=False
    )
    model = MapNet(mapnet=posenet)

    checkpoint = torch.load(
        str(weights_path),
        map_location="cpu",
        weights_only=False
    )
    load_state_dict(model, checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Primer batch para validar dimensiones y preparar el tensor del benchmark.
    iterator = iter(loader)
    try:
        first_data, _ = next(iterator)
    except StopIteration:
        raise RuntimeError("El DataLoader no produjo ninguna muestra.")

    if first_data.ndim != 5:
        raise RuntimeError(
            "Se esperaba entrada (B,T,C,H,W); se recibió {}".format(
                tuple(first_data.shape)
            )
        )
    if first_data.shape[0] != 1:
        raise RuntimeError("El benchmark requiere batch_size=1.")
    if first_data.shape[1] != num_steps:
        raise RuntimeError(
            "El número de imágenes del clip ({}) no coincide con steps ({})."
            .format(first_data.shape[1], num_steps)
        )

    sample_device = first_data.to(device, non_blocking=True)

    print("\n========== CONFIGURACIÓN ==========")
    print("Device             :", device)
    if device.type == "cuda":
        print("GPU                :", torch.cuda.get_device_name(device))
    print("Checkpoint         :", weights_path)
    print("Config             :", config_path)
    print("Dataset            :", scene_dir)
    print("Clips en MF        :", len(dataset))
    print("Clip               : {} imágenes".format(num_steps))
    print("Skip               :", skip)
    print("Temporal span      : {} frames".format(
        (num_steps - 1) * skip
    ))
    print("Input tensor       :", tuple(first_data.shape))
    print("DataLoader workers :", args.num_workers)
    print("Warmup             :", args.warmup)
    print("Iterations         :", args.iterations)

    # Verificación de la salida antes de medir.
    with torch.inference_mode():
        output = model(sample_device)
    synchronize(device)
    print("Output tensor      :", tuple(output.shape))

    # ---------------------------------------------------------------
    # 1. Inferencia pura: tensor ya preprocesado y en el dispositivo.
    # ---------------------------------------------------------------
    with torch.inference_mode():
        for _ in range(args.warmup):
            _ = model(sample_device)
        synchronize(device)

        pure_times = []
        for _ in range(args.iterations):
            synchronize(device)
            start = time.perf_counter()
            _ = model(sample_device)
            synchronize(device)
            pure_times.append(time.perf_counter() - start)

    pure_summary = summarize_times(pure_times)

    # ---------------------------------------------------------------
    # 2. Pipeline dataset -> transferencia -> inferencia.
    # Incluye espera/lectura/preprocesamiento del DataLoader.
    # ---------------------------------------------------------------
    pipeline_times = []
    loader_iter = iter(loader)

    with torch.inference_mode():
        # Calentamiento del pipeline. Ya se consumió el primer batch.
        # Se reinicia el iterador para que el conteo sea independiente.
        del loader_iter
        loader_iter = iter(loader)

        for _ in range(args.warmup):
            try:
                data, _ = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                data, _ = next(loader_iter)
            data = data.to(device, non_blocking=True)
            _ = model(data)
        synchronize(device)

        loader_iter = iter(loader)
        for _ in range(args.iterations):
            start = time.perf_counter()
            try:
                data, _ = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                data, _ = next(loader_iter)

            data = data.to(device, non_blocking=True)
            _ = model(data)
            synchronize(device)
            pipeline_times.append(time.perf_counter() - start)

    pipeline_summary = summarize_times(pipeline_times)

    results = {
        "benchmark": "MapNet Bebop inference",
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda" else None
        ),
        "checkpoint": str(weights_path),
        "config": str(config_path),
        "dataset_scene": str(scene_dir),
        "dataset_clips": int(len(dataset)),
        "steps": int(num_steps),
        "skip": int(skip),
        "temporal_span_frames": int((num_steps - 1) * skip),
        "input_shape": list(first_data.shape),
        "output_shape": list(output.shape),
        "batch_size": 1,
        "num_workers": int(args.num_workers),
        "warmup_iterations": int(args.warmup),
        "measured_iterations": int(args.iterations),
        "pure_inference": pure_summary,
        "dataset_to_prediction": pipeline_summary,
        "interpretation": {
            "unit": "one clip per prediction",
            "not_camera_fps": (
                "These are clips/predictions per second, not raw camera FPS. "
                "A live sliding-window system would need to process one new "
                "clip for each desired output pose."
            ),
            "pipeline_scope": (
                "Includes MF/DataLoader image loading and transforms, "
                "host-to-device transfer, and model forward. Excludes ROS, "
                "Bebop Wi-Fi transport, and live video decoding."
            )
        }
    }

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else (
            GEOMAPNET_DIR / "benchmark_results" /
            "mapnet_{}_T{}_{}.json".format(
                args.scene,
                num_steps,
                time.strftime("%Y%m%d_%H%M%S")
            )
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("\n========== RESULTADOS ==========")
    for title, summary in (
        ("INFERENCIA PURA", pure_summary),
        ("DATASET -> PREDICCIÓN", pipeline_summary),
    ):
        print("\n{}".format(title))
        print("  Latencia media   : {:.3f} ms".format(summary["mean_ms"]))
        print("  Latencia mediana : {:.3f} ms".format(summary["median_ms"]))
        print("  Latencia P95     : {:.3f} ms".format(summary["p95_ms"]))
        print("  Latencia P99     : {:.3f} ms".format(summary["p99_ms"]))
        print("  Latencia máxima  : {:.3f} ms".format(summary["max_ms"]))
        print("  Clips/s (media)  : {:.2f}".format(
            summary["clips_per_second_mean_latency"]
        ))

        if num_steps == 1:
            print("  Predicciones/s   : {:.2f}".format(
                summary["clips_per_second_mean_latency"]
            ))

    print("\nReferencia Bebop: 30 FPS = 33.33 ms por nueva predicción.")
    print("Resultados guardados en:", output_path)
    print(
        "\nNOTA: el pipeline medido no incluye ROS ni el stream real del Bebop."
    )


if __name__ == "__main__":
    main()
