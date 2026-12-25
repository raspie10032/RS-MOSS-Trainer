"""Version checks shared by the optional extension, Boost and its GPU probes."""

TORCH_REQUIREMENT = "PyTorch 2.14.0 built with NVIDIA CUDA 13.0 or 13.1"
BOOST_REQUIREMENT = TORCH_REQUIREMENT + " and Triton 3.8.0"


def supports_torch(torch):
    # Local builds need not carry the wheel's +cuNNN suffix.
    release, _, local = torch.__version__.partition("+")
    cuda = torch.version.cuda
    if release != "2.14.0" or torch.version.hip or cuda not in ("13.0", "13.1"):
        return False
    tag = local.split(".")[0]
    if tag.startswith(("cpu", "rocm", "xpu")):
        return False
    if tag.startswith("cu") and tag[2:3].isdigit():
        return tag == "cu" + cuda.replace(".", "")
    return True


def supports_boost(torch, triton):
    return supports_torch(torch) and triton.__version__ == "3.8.0"
