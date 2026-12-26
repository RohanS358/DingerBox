#!/usr/bin/env bash
# Build the standalone download: dist/dingerbox/ and an archive of it. Needs git, cmake, a C++ compiler and Python 3.11 or newer.
# usage: packaging/build.sh NAME          for example linux-x64. Set WORK to keep build files elsewhere, PYTHON to choose an interpreter.
set -euo pipefail
name=$1; root=$(cd "$(dirname "$0")/.." && pwd); work=${WORK:-$root/build}; jobs=${JOBS:-4}; mkdir -p "$work"; work=$(cd "$work" && pwd)
commit=c0d851d55b9342d1901bf65512dc97f1d2494f7c                       # llama.cpp of 26 December 2026
native() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
export LLAMA; LLAMA=$(native "$work/llama.cpp")
if [ ! -d "$LLAMA/.git" ]; then git init -q "$LLAMA"; git -C "$LLAMA" remote add origin https://github.com/ggml-org/llama.cpp; fi
git -C "$LLAMA" cat-file -e $commit 2>/dev/null || git -C "$LLAMA" fetch -q --depth 1 origin $commit
git -C "$LLAMA" checkout -q $commit
link=""; case "$(uname -s)" in Linux) link="-static-libstdc++ -static-libgcc";; Darwin) export MACOSX_DEPLOYMENT_TARGET=14.0;; esac
cmake -S "$LLAMA" -B "$LLAMA/build-static" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_METAL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_EXE_LINKER_FLAGS="$link" > "$work/cmake.log"
cmake --build "$LLAMA/build-static" --config Release -j "$jobs" --target llama-quantize >> "$work/cmake.log"
[ -d "$work/venv" ] || "${PYTHON:-python3}" -m venv "$work/venv"
py=$work/venv/bin/python; [ -x "$py" ] || py=$work/venv/Scripts/python.exe
case "$(uname -s)" in Darwin) index=();; *) index=(--index-url https://download.pytorch.org/whl/cpu);; esac
"$py" -m pip install -q torch==2.11.0 ${index[@]+"${index[@]}"}
"$py" -m pip install -q "$LLAMA/gguf-py" transformers==5.19.0 accelerate sentencepiece protobuf "rich>=13" numpy "pyinstaller>=6.11"
cd "$root"; "$py" -m PyInstaller --noconfirm --log-level WARN --distpath "$(native "$work/dist")" --workpath "$(native "$work/pyinstaller")" packaging/dingerbox.spec
cd "$work/dist"
case "$name" in windows*) f=dingerbox-$name.zip; rm -f "$f"; 7z a -bso0 "$f" dingerbox;; *) f=dingerbox-$name.tar.gz; tar -czf "$f" dingerbox;; esac
if command -v sha256sum >/dev/null; then sha256sum "$f"; else shasum -a 256 "$f"; fi | sed 's/ \*/  /' > "$f.sha256"; ls -l "$f"; cat "$f.sha256"
