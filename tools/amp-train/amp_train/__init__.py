"""llamAmpere Direct AI+ GGUF LoRA / QAT Training & Hybrid RAM/VRAM Offload Bridge."""

from .ffi import AmpTrainError, AmpDType, load_amp_train_lib
from .gguf_loader import AmpGGUFFile, AmpTensorSpec, AmpWeightHandle
from .offload import OffloadPlan, HybridOffloadManager, plan_hybrid_offload
from .linear import AmpGGUFLinear, AmpGGUFMoELinear, AmpGGUFEmbedding, AmpGGUFLoRAFunction
from .head_loss import amp_chunked_head_loss, AmpChunkedHeadLossFunction
from .lora_export import export_lora_gguf
from .binder import AmpGGUFModelBinder, AmpTransformerStack
from .drafter_qat import AmpDrafterQATHook

__all__ = [
    "AmpTrainError",
    "AmpDType",
    "load_amp_train_lib",
    "AmpGGUFFile",
    "AmpTensorSpec",
    "AmpWeightHandle",
    "OffloadPlan",
    "HybridOffloadManager",
    "plan_hybrid_offload",
    "AmpGGUFLinear",
    "AmpGGUFMoELinear",
    "AmpGGUFEmbedding",
    "AmpGGUFLoRAFunction",
    "amp_chunked_head_loss",
    "AmpChunkedHeadLossFunction",
    "export_lora_gguf",
    "AmpGGUFModelBinder",
    "AmpTransformerStack",
    "AmpDrafterQATHook",
]
