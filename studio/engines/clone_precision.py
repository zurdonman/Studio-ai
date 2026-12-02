"""Decisión de precisión para los motores de clonación de voz en GPU.

La T4 de Colab (Turing, SM 7.5) no soporta BF16 pero sí FP16 nativo. Los pesos
pequeños de estos motores de voz cargan igual de bien en FP16, así que la
compuerta rígida «solo BF16» dejaba sin usar la T4 para clonar. Esta decisión
es pura (sin importar torch) para poder testearla sin GPU.
"""
from __future__ import annotations

from typing import Any, Optional


def pick_precision(gpu: Optional[dict]) -> Optional[str]:
    """Devuelve «bfloat16», «float16» o None (sin GPU utilizable).

    - GPU con BF16 (Ampere+): «bfloat16».
    - GPU CUDA sin BF16 (T4/Turing): «float16».
    - Sin GPU o VRAM nula: None; el motor lanza su error propio.
    """
    if not gpu or not gpu.get("has_gpu"):
        return None
    if gpu.get("bf16_supported"):
        return "bfloat16"
    return "float16"


def precision_warning(engine_label: str, precision: str) -> Optional[str]:
    """Aviso para la tarea cuando se usa FP16 en una GPU sin BF16."""
    if precision != "float16":
        return None
    return (
        f"{engine_label}: esta GPU no soporta BF16 (p. ej. T4/Turing); se usa FP16, "
        "modo experimental sin prueba específica. Si buscas máxima fidelidad de "
        "clonación, usa una L4 o A100."
    )
