#!/bin/sh
# Install the standalone DingerBox for Linux or macOS, without root:  curl -fsSL https://raw.githubusercontent.com/RohanS358/DingerBox/main/install.sh | sh
# It goes to ~/.local/share/dingerbox with a link in ~/.local/bin. Delete these two to remove it.
set -eu
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) name=linux-x64;; Darwin-arm64) name=macos-arm64;;
  *) echo "There is no download for $(uname -s) $(uname -m). Install with Python instead: https://github.com/RohanS358/DingerBox#install" >&2; exit 1;;
esac
url=${DINGERBOX_URL:-https://github.com/RohanS358/DingerBox/releases/latest/download}; f=dingerbox-$name.tar.gz
share=${XDG_DATA_HOME:-$HOME/.local/share}; bin=$HOME/.local/bin; mkdir -p "$share" "$bin"
tmp=$(mktemp -d "$share/.dingerbox-XXXXXX"); trap 'rm -rf "$tmp"' EXIT; cd "$tmp"
echo "Downloading $f"; curl -fL --progress-bar -O "$url/$f"; curl -fsSLO "$url/$f.sha256"
if command -v sha256sum >/dev/null; then sha256sum -c "$f.sha256" >/dev/null; else shasum -a 256 -c "$f.sha256" >/dev/null; fi || { echo "The download is damaged: checksum mismatch" >&2; exit 1; }
tar -xzf "$f"; "$tmp/dingerbox/dingerbox" --version >/dev/null
rm -rf "$share/dingerbox"; mv "$tmp/dingerbox" "$share/dingerbox"; ln -sf "$share/dingerbox/dingerbox" "$bin/dingerbox"
echo "Installed DingerBox $("$bin/dingerbox" --version)."
case ":$PATH:" in *":$bin:"*) echo "Run: dingerbox";; *) echo "Run: $bin/dingerbox    (add $bin to your PATH to call it by name)";; esac
