"""設備管理模組 - 支援 MPS/CUDA/CPU"""
import torch


def get_device(preference: str = "auto") -> torch.device:
    """
    獲取最佳可用設備

    Args:
        preference: 設備偏好 ("auto", "mps", "cuda", "cpu")

    Returns:
        torch.device: 選定的設備
    """
    if preference == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")
    elif preference == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            print("警告: MPS 不可用，使用 CPU")
            return torch.device("cpu")
    elif preference == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        else:
            print("警告: CUDA 不可用，使用 CPU")
            return torch.device("cpu")
    else:
        return torch.device("cpu")


def get_device_info() -> dict:
    """
    獲取設備資訊

    Returns:
        dict: 包含設備可用性資訊
    """
    info = {
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "cpu_available": True,
    }

    if info["cuda_available"]:
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_device_name"] = torch.cuda.get_device_name(0)

    return info
