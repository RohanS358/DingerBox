# PyInstaller recipe, run by build.sh. LLAMA is a llama.cpp folder with llama-quantize already built.
import os, sys
from importlib.metadata import distributions
from PyInstaller.utils.hooks import collect_submodules, copy_metadata
L = os.environ["LLAMA"]; root = os.path.dirname(SPECPATH); exe = "llama-quantize" + (".exe" if os.name == "nt" else ""); sys.path.insert(0, L)
quant = next(p for p in (os.path.join(L, "build-static", "bin", *d, exe) for d in ([], ["Release"])) if os.path.isfile(p))
data = [(L + "/convert_hf_to_gguf.py", "llama.cpp"), (L + "/LICENSE", "licenses/llama.cpp"), (root + "/LICENSE", ".")]
for d in distributions():                                          # everything in the package keeps its licence
    data += [(str(d.locate_file(f)), "licenses/" + d.metadata["Name"]) for f in d.files or [] if ".dist-info" in str(f) and any(w in f.name.upper() for w in ("LICENSE", "LICENCE", "COPYING", "NOTICE")) and os.path.isfile(d.locate_file(f))]
for n in ("transformers", "accelerate", "gguf", "sentencepiece", "protobuf"): data += copy_metadata(n, recursive=True)      # Transformers asks which versions are installed
a = Analysis([SPECPATH + "/entry.py"], pathex=[root, L], datas=data, binaries=[(quant, "llama.cpp/bin")],
             hiddenimports=collect_submodules("conversion") + collect_submodules("gguf") + collect_submodules("transformers", filter=lambda n: ".testing" not in n and ".kernels" not in n, on_error="ignore") + ["accelerate", "sentencepiece", "google.protobuf"],
             excludes=["tkinter", "matplotlib", "IPython", "pytest", "tensorboard", "torchvision", "torchaudio", "pip"],
             module_collection_mode={"transformers": "pyz+py"})      # transformers finds its parts by looking at its own source files
exe_ = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="dingerbox", console=True)
COLLECT(exe_, a.binaries, a.datas, name="dingerbox")
