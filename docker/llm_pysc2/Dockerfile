# syntax=docker/dockerfile:1.6
# StarCraft II 4.10 + NKAI-Decision-Team/LLM-PySC2 (v0.1 @ 551c863475c0c4a96a181080974d24b59589e9f3)
#
# Build (after reviewing Blizzard's StarCraft II AI and Machine Learning License:
# https://blzdistsc2-a.akamaihd.net/AI_AND_MACHINE_LEARNING_LICENSE.html):
#
#   # Option 1: use a pre-downloaded local/sc2_cache/SC2.4.10.zip (fast, avoids re-download):
#   docker buildx build --load --platform linux/amd64 \
#     --build-arg SC2_EULA=iagreetotheeula \
#     --build-context sc2=local/sc2_cache \
#     --build-context envs=src/benchrunner/envs \
#     -f docker/llm_pysc2/Dockerfile \
#     -t benchrunner/llm-pysc2:0.1 docker/llm_pysc2
#
#   # Option 2: download SC2.4.10.zip directly during build (no local cache dir needed):
#   docker buildx build --load --platform linux/amd64 \
#     --build-arg SC2_EULA=iagreetotheeula \
#     --build-arg SC2_DOWNLOAD=1 \
#     --build-context envs=src/benchrunner/envs \
#     -f docker/llm_pysc2/Dockerfile \
#     -t benchrunner/llm-pysc2:0.1 docker/llm_pysc2

# Default empty stage so `--build-context sc2=...` is optional when SC2_DOWNLOAD=1.
FROM scratch AS sc2

# Unpack Blizzard SC2 4.10 and clone LLM-PySC2 on the host's native CPU ($BUILDPLATFORM)
# so unzip/git run at native speed even when building linux/amd64 on an arm64 host.
FROM --platform=$BUILDPLATFORM alpine:3.20 AS assets

ARG SC2_EULA=""
ARG SC2_DOWNLOAD="0"
ARG SC2_URL="https://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip"
ARG LLM_PYSC2_REPO="https://github.com/NKAI-Decision-Team/LLM-PySC2.git"
ARG LLM_PYSC2_COMMIT="551c863475c0c4a96a181080974d24b59589e9f3"

RUN apk add --no-cache bash curl git unzip

RUN --mount=type=bind,from=sc2,source=.,target=/sc2_cache,readonly \
    bash -euo pipefail -c '\
      if [ "${SC2_EULA}" != "iagreetotheeula" ]; then \
        echo "ERROR: pass --build-arg SC2_EULA=iagreetotheeula to accept Blizzard SC2 AI & ML License." >&2; \
        exit 1; \
      fi; \
      mkdir -p /opt; \
      if [ -f /sc2_cache/SC2.4.10.zip ]; then \
        ZIP_PATH=/sc2_cache/SC2.4.10.zip; \
      elif [ "${SC2_DOWNLOAD}" = "1" ]; then \
        curl -fL --retry 3 -o /tmp/SC2.4.10.zip "${SC2_URL}"; \
        ZIP_PATH=/tmp/SC2.4.10.zip; \
      else \
        echo "ERROR: SC2.4.10.zip not found in sc2 build-context and SC2_DOWNLOAD!=1." >&2; \
        exit 1; \
      fi; \
      unzip -q -P "${SC2_EULA}" "${ZIP_PATH}" -d /opt; \
      rm -f /tmp/SC2.4.10.zip; \
      test -x /opt/StarCraftII/Versions/Base75689/SC2_x64'

RUN bash -euo pipefail -c '\
      git clone "${LLM_PYSC2_REPO}" /opt/llm_pysc2; \
      git -C /opt/llm_pysc2 checkout --detach "${LLM_PYSC2_COMMIT}"; \
      rm -rf /opt/llm_pysc2/.git /opt/llm_pysc2/docs; \
      mkdir -p /opt/StarCraftII/Maps /opt/llm_pysc2/llm_log; \
      cp -r /opt/llm_pysc2/llm_pysc2/maps/llm_pysc2 /opt/StarCraftII/Maps/llm_pysc2; \
      cp -r /opt/llm_pysc2/llm_pysc2/maps/llm_smac /opt/StarCraftII/Maps/llm_smac'

FROM --platform=linux/amd64 python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    SC2PATH=/opt/StarCraftII \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    SDL_VIDEODRIVER=dummy \
    SDL_AUDIODRIVER=dummy

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      ffmpeg \
      git \
      libgl1 \
      libglib2.0-0 \
      libglu1-mesa \
      libosmesa6 \
      libsdl2-2.0-0 \
      libsm6 \
      libxext6 \
      libxrender1 \
      unzip \
    && ldconfig \
    && rm -rf /var/lib/apt/lists/*

# Install upstream Python dependencies (skipping enum34 which breaks stdlib enum on Python 3.10).
RUN pip install --no-cache-dir \
      "absl-py>=0.1.0,<3" \
      "deepdiff<8" \
      "dm_env" \
      "mock" \
      "mpyq" \
      "numpy<2" \
      "portpicker>=1.2.0" \
      "protobuf==3.20.0" \
      "openai==0.28.1" \
      "pygame" \
      "requests" \
      "s2clientprotocol>=4.10.1.75800.0" \
      "s2protocol" \
      "sk-video" \
      "websocket-client" \
      "loguru" \
      "pillow" \
      "llamaapi" \
      "zhipuai"

COPY --from=assets /opt/StarCraftII /opt/StarCraftII
COPY --from=assets /opt/llm_pysc2 /opt/llm_pysc2

RUN pip install --no-cache-dir "sniffio" \
    && pip install --no-cache-dir --no-deps -e /opt/llm_pysc2

COPY --from=envs _llm_pysc2_server.py /opt/benchrunner/_llm_pysc2_server.py

WORKDIR /opt/llm_pysc2
EXPOSE 8000
ENTRYPOINT ["python", "/opt/benchrunner/_llm_pysc2_server.py"]
