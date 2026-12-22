import torch


def main():

    print("=" * 50)
    print("FABRIC VISION - GPU CHECK")
    print("=" * 50)

    print("PyTorch version:", torch.__version__)
    print("CUDA version:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        print("GPU is not available.")
        return

    device = torch.device("cuda:0")

    print("GPU name:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)

    total_memory = properties.total_memory / (1024 ** 3)

    print(f"Total VRAM: {total_memory:.2f} GB")

    # Test GPU computation
    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)

    c = torch.matmul(a, b)

    torch.cuda.synchronize()

    print("Tensor device:", c.device)
    print("Tensor shape:", c.shape)

    print("GPU computation successful!")


if __name__ == "__main__":
    main()