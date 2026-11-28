#!/usr/bin/env python3
# analyze_mapnet_training.py
"""
Analiza automáticamente entrenamientos MapNet.

Busca:
    /data/research/mapnet/geomapnet/scripts/logs/

Genera:
    /data/research/mapnet/eval_results/training_analysis/<experimento>/

Uso:

    # Analizar entrenamiento más reciente
    python src/evaluation/analyze_mapnet_training.py

    # Analizar el más reciente incluyendo checkpoints
    python src/evaluation/analyze_mapnet_training.py --include-checkpoints

    # Analizar todos los entrenamientos
    python src/evaluation/analyze_mapnet_training.py --all-experiments

    # Analizar todos incluyendo checkpoints
    python src/evaluation/analyze_mapnet_training.py --all-experiments --include-checkpoints

    # Analizar entrenamiento específico
    python src/evaluation/analyze_mapnet_training.py --experiment NOMBRE --include-checkpoints

    # Listar entrenamientos
    python src/evaluation/analyze_mapnet_training.py --list-all

Cuando se utiliza --include-checkpoints, genera:
    - Ranking de checkpoints por entrenamiento.
    - Identificación del mejor checkpoint de cada entrenamiento.
    - Resumen global de los mejores checkpoints.
    - CSV global con los resultados.
"""

import argparse
import csv
import re
from pathlib import Path
from datetime import datetime


# ============================================================
# PATHS
# ============================================================

MAPNET_ROOT = Path(__file__).resolve().parents[2]

LOGS_ROOT = MAPNET_ROOT / "geomapnet" / "scripts" / "logs"

OUTPUT_ROOT = (
    MAPNET_ROOT / "eval_results" / "training_analysis"
)


# ============================================================
# REGEX
# ============================================================

VAL_PATTERN = re.compile(
    r"Val .*?Epoch\s+(\d+),\s*val_loss\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
)

CHECKPOINT_EPOCH_PATTERN = re.compile(
    r"(?:epoch|checkpoint)[_-]?(\d+)",
    re.IGNORECASE
)


# ============================================================
# DISCOVERY
# ============================================================

def discover_experiments():

    if not LOGS_ROOT.exists():
        raise FileNotFoundError(
            f"No se encontró el directorio de logs: {LOGS_ROOT}"
        )

    experiments = []

    for log_path in LOGS_ROOT.rglob("log.txt"):

        experiments.append({
            "name": log_path.parent.name,
            "directory": log_path.parent,
            "log": log_path,
            "modified": log_path.stat().st_mtime,
        })

    return sorted(
        experiments,
        key=lambda item: item["modified"],
        reverse=True
    )


def select_experiment(experiments, requested_name=None):

    if not experiments:
        raise RuntimeError(
            f"No se encontraron archivos log.txt en {LOGS_ROOT}"
        )

    if requested_name:

        matches = [
            exp for exp in experiments
            if exp["name"] == requested_name
        ]

        if not matches:
            raise ValueError(
                f"No se encontró el experimento '{requested_name}'."
            )

        return matches[0]

    return experiments[0]


# ============================================================
# LOG ANALYSIS
# ============================================================

def parse_validation_history(log_path):

    history = []

    with log_path.open("r", errors="replace") as file:

        for line in file:

            match = VAL_PATTERN.search(line)

            if match:

                history.append({
                    "epoch": int(match.group(1)),
                    "val_loss": float(match.group(2)),
                })

    # Conservar el último registro de cada época.
    by_epoch = {}

    for item in history:
        by_epoch[item["epoch"]] = item["val_loss"]

    history = [
        {"epoch": epoch, "val_loss": loss}
        for epoch, loss in sorted(by_epoch.items())
    ]

    if not history:
        raise RuntimeError(
            f"No se encontraron validaciones en:\n{log_path}"
        )

    return history


# ============================================================
# CHECKPOINT ANALYSIS
# ============================================================

def find_checkpoints(experiment_dir):
    """
    Encuentra checkpoints cuyo nombre contiene su época.

    Ejemplos reconocidos:
        epoch_460.pth.tar
        epoch_1880.pth.tar
        checkpoint_1880_flu.pth.tar

    best_model.pth.tar se detecta como archivo, pero no se
    asocia automáticamente con una época porque su nombre
    no contiene ese dato.
    """

    checkpoints = []

    for path in experiment_dir.rglob("*.pth*"):

        if not path.is_file():
            continue

        match = CHECKPOINT_EPOCH_PATTERN.search(path.name)

        epoch = int(match.group(1)) if match else None

        checkpoints.append({
            "path": path,
            "name": path.name,
            "epoch": epoch,
            "size_mb": path.stat().st_size / (1024 ** 2),
            "modified": path.stat().st_mtime,
        })

    return sorted(
        checkpoints,
        key=lambda item: (
            item["epoch"] is None,
            item["epoch"] if item["epoch"] is not None
            else item["modified"]
        )
    )


def rank_saved_checkpoints(history, checkpoints):
    """
    Ordena los checkpoints por val_loss.

    Solamente considera archivos que:
        1. Tienen una época identificable en su nombre.
        2. Tienen una validación correspondiente en el log.

    La validación de la época N se asocia con el checkpoint
    epoch_N, suponiendo que el entrenamiento guarda los pesos
    de esa misma época después de validar.
    """

    validation_by_epoch = {
        item["epoch"]: item["val_loss"]
        for item in history
    }

    saved_epochs = []

    for cp in checkpoints:

        epoch = cp["epoch"]

        if epoch is None:
            continue

        if epoch not in validation_by_epoch:
            continue

        saved_epochs.append({
            "epoch": epoch,
            "val_loss": validation_by_epoch[epoch],
            "checkpoint": cp["path"],
            "checkpoint_name": cp["name"],
            "size_mb": cp["size_mb"],
        })

    return sorted(
        saved_epochs,
        key=lambda item: item["val_loss"]
    )


# ============================================================
# CSV OUTPUT
# ============================================================

def save_history_csv(history, output_dir):

    path = output_dir / "validation_history.csv"

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["epoch", "val_loss"]
        )

        writer.writeheader()
        writer.writerows(history)

    return path


def save_top_epochs_csv(top_epochs, output_dir):

    path = output_dir / "top_epochs.csv"

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["rank", "epoch", "val_loss"]
        )

        writer.writeheader()

        for rank, item in enumerate(top_epochs, start=1):

            writer.writerow({
                "rank": rank,
                "epoch": item["epoch"],
                "val_loss": item["val_loss"],
            })

    return path


def save_saved_checkpoint_ranking(ranking, output_dir):

    path = output_dir / "saved_checkpoints_ranking.csv"

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "rank",
                "epoch",
                "val_loss",
                "checkpoint",
                "size_mb",
            ]
        )

        writer.writeheader()

        for rank, item in enumerate(ranking, start=1):

            writer.writerow({
                "rank": rank,
                "epoch": item["epoch"],
                "val_loss": item["val_loss"],
                "checkpoint": str(item["checkpoint"]),
                "size_mb": f"{item['size_mb']:.2f}",
            })

    return path


def save_global_checkpoint_summary(results):
    """
    Guarda el mejor checkpoint de cada entrenamiento
    en un único CSV global.
    """

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    path = OUTPUT_ROOT / "best_checkpoints_all_experiments.csv"

    fieldnames = [
        "experiment",
        "best_epoch",
        "val_loss",
        "checkpoint",
        "checkpoint_path",
        "size_mb",
    ]

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for item in results:

            writer.writerow({
                "experiment": item["experiment"],
                "best_epoch": (
                    item["epoch"]
                    if item["epoch"] is not None
                    else ""
                ),
                "val_loss": (
                    f"{item['val_loss']:.8f}"
                    if item["val_loss"] is not None
                    else ""
                ),
                "checkpoint": item["checkpoint"],
                "checkpoint_path": item["path"],
                "size_mb": (
                    f"{item['size_mb']:.2f}"
                    if item["size_mb"] is not None
                    else ""
                ),
            })

    return path


# ============================================================
# PLOT
# ============================================================

def save_plot(history, best_epoch, output_dir):

    try:
        import matplotlib.pyplot as plt

    except ImportError:
        print("[AVISO] matplotlib no está instalado.")
        return None

    epochs = [item["epoch"] for item in history]
    losses = [item["val_loss"] for item in history]

    best_loss = min(losses)

    plt.figure(figsize=(12, 6))

    plt.plot(
        epochs,
        losses,
        label="Validation loss"
    )

    plt.scatter(
        [best_epoch],
        [best_loss],
        label=f"Best epoch: {best_epoch}",
        zorder=3
    )

    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.title("MapNet - Validation history")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = output_dir / "validation_loss.png"

    plt.savefig(path, dpi=160)
    plt.close()

    return path


# ============================================================
# INDIVIDUAL SUMMARY
# ============================================================

def save_summary(
    experiment,
    history,
    best_epoch,
    best_loss,
    top_epochs,
    output_dir,
    checkpoint_ranking=None,
    checkpoints=None,
):

    path = output_dir / "summary.txt"

    with path.open("w") as file:

        file.write("MAPNET TRAINING ANALYSIS\n")
        file.write("=" * 65 + "\n\n")

        file.write(f"Experiment: {experiment['name']}\n")
        file.write(f"Log: {experiment['log']}\n")
        file.write(
            f"Training directory: {experiment['directory']}\n"
        )

        file.write(f"Validation epochs: {len(history)}\n")
        file.write(f"First epoch: {history[0]['epoch']}\n")
        file.write(f"Last epoch: {history[-1]['epoch']}\n\n")

        file.write(f"Best validation epoch: {best_epoch}\n")
        file.write(f"Best validation loss: {best_loss:.8f}\n\n")

        file.write("TOP 10 VALIDATION EPOCHS\n")
        file.write("-" * 65 + "\n")

        for rank, item in enumerate(top_epochs, start=1):

            file.write(
                f"{rank:2d}. Epoch {item['epoch']:4d} "
                f"| val_loss: {item['val_loss']:.8f}\n"
            )

        if checkpoint_ranking is not None:

            file.write("\nCHECKPOINT INFORMATION\n")
            file.write("-" * 65 + "\n")

            file.write(
                f"Total checkpoint files: {len(checkpoints)}\n"
            )

            if checkpoint_ranking:

                file.write(
                    f"Epoch-associated checkpoints: "
                    f"{len(checkpoint_ranking)}\n\n"
                )

                file.write("TOP 10 EPOCHS WITH SAVED CHECKPOINTS\n")
                file.write("-" * 65 + "\n")

                for rank, item in enumerate(
                    checkpoint_ranking[:10],
                    start=1
                ):

                    file.write(
                        f"{rank:2d}. Epoch {item['epoch']:4d} "
                        f"| val_loss: {item['val_loss']:.8f}\n"
                    )

                    file.write(
                        f"    Checkpoint: {item['checkpoint']}\n"
                    )

                best = checkpoint_ranking[0]

                file.write("\nBEST SAVED CHECKPOINT\n")
                file.write("-" * 65 + "\n")

                file.write(f"Epoch: {best['epoch']}\n")
                file.write(f"Val loss: {best['val_loss']:.8f}\n")
                file.write(
                    f"Checkpoint: {best['checkpoint']}\n"
                )

            else:

                file.write(
                    "\nNo se encontraron checkpoints asociados "
                    "a épocas con validación.\n"
                )

            unnumbered = [
                cp for cp in checkpoints
                if cp["epoch"] is None
            ]

            if unnumbered:

                file.write("\nCHECKPOINTS WITHOUT IDENTIFIED EPOCH\n")
                file.write("-" * 65 + "\n")

                for cp in unnumbered:
                    file.write(f"{cp['path']}\n")

                file.write(
                    "\nEstos archivos no se incluyen en el ranking "
                    "porque su nombre no permite identificar la época.\n"
                )

    return path


# ============================================================
# EXPERIMENT ANALYSIS
# ============================================================

def analyze_experiment(experiment, include_checkpoints=False):

    print("\n" + "=" * 75)
    print(f"ANALIZANDO: {experiment['name']}")
    print("=" * 75)

    history = parse_validation_history(experiment["log"])

    best = min(
        history,
        key=lambda item: item["val_loss"]
    )

    best_epoch = best["epoch"]
    best_loss = best["val_loss"]

    top_epochs = sorted(
        history,
        key=lambda item: item["val_loss"]
    )[:10]

    print(f"\nÉpocas evaluadas: {len(history)}")
    print(f"Mejor época de validación: {best_epoch}")
    print(f"Mejor val_loss: {best_loss:.8f}")

    checkpoints = None
    checkpoint_ranking = None

    result = {
        "experiment": experiment["name"],
        "epoch": None,
        "val_loss": None,
        "checkpoint": "",
        "path": "",
        "size_mb": None,
    }

    if include_checkpoints:

        checkpoints = find_checkpoints(
            experiment["directory"]
        )

        checkpoint_ranking = rank_saved_checkpoints(
            history,
            checkpoints
        )

        print(f"\nCheckpoints encontrados: {len(checkpoints)}")

        print("\nTOP 10 MEJORES ÉPOCAS CON CHECKPOINT")
        print("-" * 90)

        if checkpoint_ranking:

            print(
                f"{'Ranking':<10}"
                f"{'Época':<12}"
                f"{'Val Loss':<15}"
                f"{'Checkpoint'}"
            )

            for rank, item in enumerate(
                checkpoint_ranking[:10],
                start=1
            ):

                print(
                    f"{rank:<10}"
                    f"{item['epoch']:<12}"
                    f"{item['val_loss']:<15.8f}"
                    f"{item['checkpoint_name']}"
                )

            best_saved = checkpoint_ranking[0]

            result.update({
                "epoch": best_saved["epoch"],
                "val_loss": best_saved["val_loss"],
                "checkpoint": best_saved["checkpoint_name"],
                "path": str(best_saved["checkpoint"]),
                "size_mb": best_saved["size_mb"],
            })

            print("\nMEJOR CHECKPOINT DISPONIBLE")
            print(f"Época: {best_saved['epoch']}")
            print(f"Val loss: {best_saved['val_loss']:.8f}")
            print(f"Archivo: {best_saved['checkpoint']}")

        else:

            print("No se encontraron checkpoints asociados.")

        # Guardar ranking individual.
        save_saved_checkpoint_ranking(
            checkpoint_ranking,
            OUTPUT_ROOT / experiment["name"]
        )

    # Output directory.
    output_dir = OUTPUT_ROOT / experiment["name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    save_history_csv(history, output_dir)
    save_top_epochs_csv(top_epochs, output_dir)

    plot_path = save_plot(
        history,
        best_epoch,
        output_dir
    )

    summary_path = save_summary(
        experiment,
        history,
        best_epoch,
        best_loss,
        top_epochs,
        output_dir,
        checkpoint_ranking,
        checkpoints,
    )

    print("\nARCHIVOS GENERADOS")
    print(f"Directorio: {output_dir}")
    print(f"Resumen: {summary_path}")

    if include_checkpoints:
        print(
            f"Ranking: "
            f"{output_dir / 'saved_checkpoints_ranking.csv'}"
        )

    if plot_path:
        print(f"Gráfica: {plot_path}")

    return result


# ============================================================
# GLOBAL SUMMARY
# ============================================================

def print_global_checkpoint_summary(results):
    """
    Imprime el mejor checkpoint disponible de cada entrenamiento.
    """

    print("\n")
    print("=" * 110)
    print("RESUMEN GLOBAL - MEJORES CHECKPOINTS DE TODOS LOS ENTRENAMIENTOS")
    print("=" * 110)

    if not results:
        print("No hay resultados disponibles.")
        return

    print(
        f"{'ENTRENAMIENTO':<38}"
        f"{'ÉPOCA':<12}"
        f"{'VAL LOSS':<15}"
        f"{'CHECKPOINT'}"
    )

    print("-" * 110)

    for item in results:

        epoch_text = (
            f"epoch_{item['epoch']}"
            if item["epoch"] is not None
            else "N/A"
        )

        loss_text = (
            f"{item['val_loss']:.8f}"
            if item["val_loss"] is not None
            else "N/A"
        )

        checkpoint_text = (
            item["checkpoint"]
            if item["checkpoint"]
            else "Sin checkpoint asociado"
        )

        print(
            f"{item['experiment']:<38}"
            f"{epoch_text:<12}"
            f"{loss_text:<15}"
            f"{checkpoint_text}"
        )

    valid = [
        item for item in results
        if item["epoch"] is not None
    ]

    print("-" * 110)

    print(f"Entrenamientos analizados: {len(results)}")
    print(f"Con checkpoint válido:    {len(valid)}")
    print(f"Sin checkpoint válido:    {len(results) - len(valid)}")

    if valid:

        global_best = min(
            valid,
            key=lambda item: item["val_loss"]
        )

        print("\nMEJOR CHECKPOINT ENTRE TODOS LOS ENTRENAMIENTOS")
        print("-" * 75)

        print(f"Entrenamiento: {global_best['experiment']}")
        print(f"Época:         {global_best['epoch']}")
        print(f"Val loss:      {global_best['val_loss']:.8f}")
        print(f"Checkpoint:    {global_best['checkpoint']}")
        print(f"Ruta:          {global_best['path']}")

    print("=" * 110)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Analiza entrenamientos MapNet."
    )

    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Nombre exacto del entrenamiento."
    )

    parser.add_argument(
        "--list-all",
        action="store_true",
        help="Lista los entrenamientos encontrados."
    )

    parser.add_argument(
        "--all-experiments",
        action="store_true",
        help="Analiza todos los entrenamientos encontrados."
    )

    parser.add_argument(
        "--include-checkpoints",
        action="store_true",
        help="Incluye análisis y ranking de checkpoints."
    )

    args = parser.parse_args()

    if args.experiment and args.all_experiments:
        parser.error(
            "--experiment y --all-experiments "
            "no pueden utilizarse juntos."
        )

    print("\n" + "=" * 75)
    print("MAPNET - AUTOMATIC TRAINING ANALYSIS")
    print("=" * 75)

    print(f"\nBuscando entrenamientos en:\n{LOGS_ROOT}")

    experiments = discover_experiments()

    print(f"\nExperimentos encontrados: {len(experiments)}")

    for exp in experiments:

        date = datetime.fromtimestamp(
            exp["modified"]
        ).strftime("%Y-%m-%d %H:%M:%S")

        print(f"  {exp['name']} | {date}")

    if args.list_all:
        return

    if args.all_experiments:

        selected_experiments = experiments

    else:

        selected_experiments = [
            select_experiment(
                experiments,
                requested_name=args.experiment
            )
        ]

    print("\n" + "=" * 75)
    print("CONFIGURACIÓN")
    print("=" * 75)

    print(f"Entrenamientos: {len(selected_experiments)}")

    print(
        "Análisis de checkpoints: "
        + (
            "ACTIVADO"
            if args.include_checkpoints
            else "DESACTIVADO"
        )
    )

    successful = 0
    failed = 0

    best_checkpoints = []

    for experiment in selected_experiments:

        try:

            result = analyze_experiment(
                experiment,
                include_checkpoints=args.include_checkpoints
            )

            successful += 1

            if args.include_checkpoints:
                best_checkpoints.append(result)

        except Exception as error:

            failed += 1

            print("\n[ERROR]")
            print(f"Experimento: {experiment['name']}")
            print(f"Motivo: {error}")

    # ========================================================
    # GLOBAL CHECKPOINT SUMMARY
    # ========================================================

    if args.include_checkpoints:

        print_global_checkpoint_summary(
            best_checkpoints
        )

        global_csv = save_global_checkpoint_summary(
            best_checkpoints
        )

        print("\nCSV GLOBAL GENERADO:")
        print(global_csv)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("RESUMEN GENERAL")
    print("=" * 75)

    print(f"Total:       {len(selected_experiments)}")
    print(f"Exitosos:    {successful}")
    print(f"Fallidos:    {failed}")

    print(f"\nResultados en:\n{OUTPUT_ROOT}")

    print("\nAnálisis terminado.")


if __name__ == "__main__":
    main()