import torch
import os

def get_device():
    # Force CPU for training if env variable is set
    if os.getenv('USE_CPU', '0') == '1':
        print("Using CPU device (forced by USE_CPU).")
        return torch.device("cpu")
    
    try:
        import torch_directml
        if torch_directml.is_available():
            dml_device = torch_directml.device()
            # Validate that a basic convolution works to avoid opaque runtime errors later.
            try:
                x = torch.randn(1, 3, 16, 16, device=dml_device)
                conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1).to(dml_device)
                _ = conv(x)
                print("DirectML is available! Using AMD GPU via DirectML.")
                return dml_device
            except RuntimeError as exc:
                print(f"DirectML detected but failed conv2d sanity check ({exc}). Falling back to CPU.")
                return torch.device("cpu")
    except ImportError:
        pass
    
    if torch.cuda.is_available():
        print("Using CUDA device.")
        return torch.device("cuda")
    
    print("Using CPU device.")
    return torch.device("cpu")
