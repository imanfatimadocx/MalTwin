# MalTwin Digital Twin image: every twin node, the network capture and the
# sandbox run from this one image (different commands). Standard library
# Python only; the behaviour emulators are compiled to static ELF binaries.
ARG BUILD_BASE=debian:bookworm-slim
ARG NODE_BASE=python:3.11-slim

FROM ${BUILD_BASE} AS build
ARG INSTALL_PKGS=1
RUN if [ "$INSTALL_PKGS" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev make \
      && rm -rf /var/lib/apt/lists/*; fi
COPY emulators /src
RUN make -C /src OUT=/out

# `docker build --target samples --output ...` copies the binaries to the host
# so the static model can analyse exactly the file the sandbox runs.
FROM scratch AS samples
COPY --from=build /out/ /

FROM ${NODE_BASE} AS node
ARG INSTALL_PKGS=1
RUN if [ "$INSTALL_PKGS" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends tcpdump iproute2 \
      && rm -rf /var/lib/apt/lists/*; fi
COPY nodes /twin
COPY --from=build /out/ /samples/
WORKDIR /twin
ENV PYTHONUNBUFFERED=1
CMD ["python3", "node.py"]
