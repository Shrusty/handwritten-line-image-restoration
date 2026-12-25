
import torch
import os

CHECKPOINT_DIR = "implementation/checkpoints"

files = [
    
    "mild_unet_best.pt",
]

for filename in files:
    path = os.path.join(CHECKPOINT_DIR, filename)

    print("\n" + "=" * 60)
    print("Checkpoint:", filename)

    if not os.path.exists(path):
        print("File not found")
        continue

    try:
        state_dict = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        if "model" in state_dict:
            state_dict = state_dict["model"]

        if not isinstance(state_dict, dict):
            print("Unexpected checkpoint format")
            continue

        tensors = {
            k: v for k, v in state_dict.items()
            if isinstance(v, torch.Tensor)
        }

        total_params = sum(
            tensor.numel() for tensor in tensors.values()
        )

        print("Tensor count:", len(tensors))
        print("Parameter count:", f"{total_params:,}")
        print("Parameter count (millions):", f"{total_params / 1e6:.2f}M")
        print("File size (MB):", f"{os.path.getsize(path) / (1024**2):.2f}")

        print("\nFirst 8 tensor shapes:")
        for name, tensor in list(tensors.items())[:8]:
            print(name, tuple(tensor.shape))

    except Exception as e:
        print("Could not inspect:", str(e))
