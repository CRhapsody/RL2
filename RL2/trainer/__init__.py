import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/data"
# 预加载 PyTorch 自带的 cublas 库，避免与系统 CUDA 12.9 的 cublasLt 版本冲突
try:
    import ctypes
    import nvidia.cublas.lib
    # nvidia.cublas.lib 可能是命名空间包，__file__ 为 None，需用 __path__ 获取目录
    if nvidia.cublas.lib.__file__ is not None:
        _nvidia_lib = os.path.dirname(nvidia.cublas.lib.__file__)
    else:
        _nvidia_lib = list(nvidia.cublas.lib.__path__)[0]
    ctypes.CDLL(os.path.join(_nvidia_lib, "libcublasLt.so.12"))
    ctypes.CDLL(os.path.join(_nvidia_lib, "libcublas.so.12"))
except Exception:
    pass  # 如果 nvidia cublas 不可用，跳过预加载

from .base import Trainer