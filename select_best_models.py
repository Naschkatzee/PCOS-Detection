import json
from pathlib import Path

ROOT = Path("experiments")

MODELS = ("resnet", "dinov2", "usfm")

for model_name in MODELS:
    model_dir = ROOT / model_name
    results = []

    for history_path in model_dir.rglob("history.json"):
        experiment_dir = history_path.parent

        # Exclude one-epoch smoke tests and incomplete runs.
        history = json.loads(
            history_path.read_text(encoding="utf-8")
        )

        if len(history) != 300:
            continue

        checkpoint = experiment_dir / "best_checkpoint.pt"

        if not checkpoint.exists():
            continue

        best_epoch = max(
            history,
            key=lambda record: record["validation"]["macro_f1"],
        )

        results.append({
            "experiment": experiment_dir.name,
            "epoch": best_epoch["epoch"],
            "macro_f1": best_epoch["validation"]["macro_f1"],
            "checkpoint": checkpoint,
        })

    results.sort(
        key=lambda result: result["macro_f1"],
        reverse=True,
    )

    print(f"\n{'=' * 65}")
    print(f"MODEL: {model_name.upper()}")
    print(f"Found {len(results)} completed experiments")
    print(f"{'=' * 65}")

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank:2d}. "
            f"Val Macro F1: {result['macro_f1']:.4f} | "
            f"Epoch: {result['epoch']:3d} | "
            f"{result['experiment']}"
        )

    if results:
        winner = results[0]

        print("\nBEST MODEL:")
        print(f"Experiment: {winner['experiment']}")
        print(f"Best epoch: {winner['epoch']}")
        print(f"Validation Macro F1: {winner['macro_f1']:.4f}")
        print(f"Checkpoint: {winner['checkpoint']}")