.PHONY: install-gen install-dev check-uv check-ffmpeg test \
	submodules submodules-pull \
	install-sim launch-sim

# ---- Submodules --------------------------------------------------------------
submodules:
	git submodule update --init --recursive

submodules-pull:
	git submodule update --remote --recursive

# ---- Python env --------------------------------------------------------------
# uv creates and fills .venv; without it every install target fails.
check-uv:
	@command -v uv >/dev/null || { \
		echo "uv is missing (needed to create .venv)." >&2; \
		echo "Install it, then re-run: curl -LsSf https://astral.sh/uv/install.sh | sh   (docs: https://docs.astral.sh/uv/)" >&2; \
		echo 'If "uv" is not found afterwards: export PATH="$$HOME/.local/bin:$$PATH"' >&2; \
		exit 1; }

# ffmpeg is a system package that uv cannot install; lerobot-train and
# lerobot-dataset-viz need it to decode videos. Check only, never install.
check-ffmpeg:
	@command -v ffmpeg >/dev/null || { \
		echo "ffmpeg is missing (needed to decode dataset videos)." >&2; \
		echo "Install it, then re-run: sudo apt-get update && sudo apt-get install -y ffmpeg   (macOS: brew install ffmpeg)" >&2; \
		exit 1; }

install-gen: check-uv check-ffmpeg submodules
	uv sync

install-dev: check-uv check-ffmpeg submodules
	uv sync --extra dev

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --extra dev pytest -q tests

# ---- Simulator ---------------------------------------------------------------
# A separate environment .venv-sim on the host (requirements-sim.txt).
install-sim: submodules
	bash scripts/install_sim_host.sh

# Interactive shell with .venv-sim active (exit to leave).
launch-sim:
	@SIM_RCFILE=1 bash --rcfile scripts/sim_env.sh -i
