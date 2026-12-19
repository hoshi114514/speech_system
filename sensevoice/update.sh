#!/usr/bin/env bash
# Sync deployable source only. Rebuild binaries/plugins on the target machine.
set -euo pipefail

SOURCE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DESTINATION="/home/liuheng/speech_system/sensevoice"
DRY_RUN=()
case "${1:-}" in
  "") ;;
  --dry-run) DRY_RUN=(--dry-run) ;;
  -h|--help)
    printf 'Usage: bash %s [--dry-run]\n' "$0"
    printf 'Sync source to %s, excluding build/cache/binary artifacts.\n' "$DESTINATION"
    printf 'Existing destination-only files are preserved; no --delete.\n'
    exit 0 ;;
  *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then printf 'Expected at most one argument.\n' >&2; exit 2; fi
command -v rsync >/dev/null || { printf 'rsync is required.\n' >&2; exit 1; }
if [[ ! -f "$SOURCE/CMakeLists.txt" || ! -d "$SOURCE/cpp" ]]; then
  printf 'Unexpected source directory: %s\n' "$SOURCE" >&2
  exit 1
fi
if [[ -L "$DESTINATION" || ( -e "$DESTINATION" && ! -d "$DESTINATION" ) ]]; then
  printf 'Destination must be a real directory, not a symlink or file: %s\n' "$DESTINATION" >&2
  exit 1
fi
if [[ "$SOURCE" == "$DESTINATION" || "$SOURCE" == "$DESTINATION/"* || "$DESTINATION" == "$SOURCE/"* ]]; then
  printf 'Source and destination must be separate, non-nested directories.\n' >&2
  exit 1
fi
# Dry-run must not create the destination. rsync can preview a missing leaf
# directory as long as its parent already exists.
if [[ ${#DRY_RUN[@]} -eq 0 ]]; then mkdir -p -- "$DESTINATION"; fi
printf 'Source: %s/\nDestination: %s/\n' "$SOURCE" "$DESTINATION"
if [[ ${#DRY_RUN[@]} -gt 0 ]]; then printf 'Preview only; no files will be changed.\n'; fi
rsync -a --checksum --itemize-changes --human-readable \
  "${DRY_RUN[@]}" \
  --exclude='.git/' \
  --exclude='build/' \
  --exclude='build-*/' \
  --exclude='build_*/' \
  --exclude='cmake-build-*/' \
  --exclude='CMakeFiles/' \
  --exclude='CMakeCache.txt' \
  --exclude='cmake_install.cmake' \
  --exclude='compile_commands.json' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='.venv/' \
  --exclude='.venv-*/' \
  --exclude='*.pyc' --exclude='*.pyo' \
  --exclude='*.o' --exclude='*.obj' \
  --exclude='*.a' --exclude='*.so' --exclude='*.so.*' \
  --exclude='*.engine' --exclude='*.plan' --exclude='*.timing.cache' \
  "$SOURCE/" "$DESTINATION/"
printf 'Source sync %s. Destination build artifacts were not modified.\n' \
  "$(if [[ ${#DRY_RUN[@]} -gt 0 ]]; then printf 'preview complete'; else printf 'complete'; fi)"
printf 'Models are outside this source directory and are not included.\n'
