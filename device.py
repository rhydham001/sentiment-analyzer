import torch

def get_device() -> str:
    """
    Smart device detection.
    Returns 'cuda' if GPU is available, 'cpu' otherwise.
    """
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_device_info() -> dict:
    """
    Returns detailed device info for display in the frontend.
    """
    if torch.cuda.is_available():
        return {
            "device": "cuda",
            "name": torch.cuda.get_device_name(0),
            "count": torch.cuda.device_count(),
            "message": f"GPU: {torch.cuda.get_device_name(0)}"
        }
    return {
        "device": "cpu",
        "name": "CPU",
        "count": 1,
        "message": "Running on CPU"
    }
