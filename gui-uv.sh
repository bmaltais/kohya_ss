#!/usr/bin/env bash
export VIRTUAL_ENV=.venv

env_var_exists() {
  if [[ -n "${!1}" ]]; then
    return 0
  else
    return 1
  fi
}

lib_path="/usr/lib/wsl/lib/"

if [ -d "$lib_path" ]; then
    if [ -z "${LD_LIBRARY_PATH}" ]; then
        export LD_LIBRARY_PATH="$lib_path"
    fi
fi

if [ -n "$SUDO_USER" ] || [ -n "$SUDO_COMMAND" ]; then
    echo "The sudo command resets the non-essential environment variables, we keep the LD_LIBRARY_PATH variable."
    LD_LIBRARY_PATH=$(sudo -i printenv LD_LIBRARY_PATH)
    export LD_LIBRARY_PATH
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR" || exit 1

# Script-only flags (not passed to kohya_gui.py):
#   --quiet      run uv quietly
#   --use-rocm   AMD ROCm 7.2 build of PyTorch (Linux x86_64), instead of CUDA
#   --use-ipex   Intel Arc (native PyTorch XPU) build of PyTorch (Linux x86_64)
# ROCm and XPU are separate uv dependency groups; see docs/Installation/uv_linux.md.
uv_quiet=""
uv_group_args=()
args=()
for arg in "$@"; do
  case "$arg" in
    --quiet) uv_quiet="--quiet" ;;
    --use-rocm) uv_group_args=(--no-default-groups --group rocm) ;;
    --use-ipex)
      uv_group_args=(--no-default-groups --group xpu)
      export NEOReadDebugKeys="${NEOReadDebugKeys:-1}"
      export ClDeviceGlobalMemSizeAvailablePercent="${ClDeviceGlobalMemSizeAvailablePercent:-100}"
      export SYCL_CACHE_PERSISTENT="${SYCL_CACHE_PERSISTENT:-1}"
      export PYTORCH_ENABLE_XPU_FALLBACK="${PYTORCH_ENABLE_XPU_FALLBACK:-1}"
      ;;
    *) args+=("$arg") ;;
  esac
done

if ! command -v uv &> /dev/null; then
  read -p "uv is not installed. We can try to install it for you, or you can install it manually from https://astral.sh/uv before running this script again. Would you like to attempt automatic installation now? [Y/n]: " install_uv
  if [[ "$install_uv" =~ ^[Yy]$ ]]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env
  else
    echo "Okay, please install uv manually from https://astral.sh/uv and then re-run this script. Exiting."
    exit 1
  fi
fi

if [[ "$uv_quiet" == "--quiet" ]]; then
  echo "Notice: uv will run in quiet mode. No indication of the uv module download and install process will be displayed."
fi

git submodule update --init --recursive

# Sync once with the groups this launch needs (cuda by default, rocm or xpu when asked).
# Then every `uv run` below the GUI, including the training launch
# (`uv run accelerate launch`), must not sync again: a bare `uv run` syncs the default
# groups (cuda) and would swap the ROCm or XPU torch back to CUDA.
uv sync $uv_quiet "${uv_group_args[@]}" || exit $?
export UV_NO_SYNC=1

echo "Launching Kohya GUI via uv..."
uv run $uv_quiet kohya_gui.py "${args[@]}"
