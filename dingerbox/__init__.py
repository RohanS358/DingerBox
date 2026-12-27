"""DingerBox: find, remove and prevent behaviour that appears only after a language model is quantized."""
__version__ = "0.4.0"
from .core import AuditResult, audit, js_divergence, load_pair
from .receipt import check, sha256, write_receipt
from .repair import nudge, nudge_gguf, safe_quantize
from .same import nudged_copies
