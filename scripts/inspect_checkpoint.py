
import torch

path = (
    "experiments/Bebop/v2_3/"
    "bebop_mapnet_wd1e-4_2000/epoch_460.pth.tar"
)

checkpoint = torch.load(
    path,
    map_location="cpu",
    weights_only=False
)

print("\nCheckpoint:", path)
print("\nTipo:", type(checkpoint))

if isinstance(checkpoint, dict):
    print("\nClaves:")
    for key, value in checkpoint.items():
        if isinstance(value, dict):
            print(f"  {key}: dict ({len(value)} elementos)")
        else:
            print(f"  {key}: {type(value).__name__} = {value if isinstance(value, (int, float, str)) else ''}")

    for key in ("epoch", "best_loss", "best_prec1"):
        if key in checkpoint:
            print(f"\n{key}: {checkpoint[key]}")
