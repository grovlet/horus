# Sprout (github.com/grovlet/sprout), the CPU engine compared with llama-server
# in issue #210. Built only by docker-compose.sprout.yml, for that comparison:
# it is not part of a release image. The release zip is checked by its SHA-256.
FROM debian:12.12-slim

ARG SPROUT_VERSION=1.3.1
ARG SPROUT_ZIP_SHA256=91559b1b33938ff5cd9d221f61d9a727896615068a91a17724d1ca5f5f4a3d13

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/*

# One layer: download, check, unpack and clean up, so the zip is not left in
# the image and its size compares fairly with llama-server's. Only the Linux
# launcher and builds are kept; the launcher picks the build for the processor
# (AVX2, AVX-512, ...) and execs it, so Sprout runs as PID 1 and the
# evaluation's memory reads of /proc/1/status count it like llama-server.
RUN curl -fsSL -o /tmp/sprout.zip \
        "https://github.com/grovlet/sprout/releases/download/v${SPROUT_VERSION}/sprout-${SPROUT_VERSION}.zip" \
    && echo "${SPROUT_ZIP_SHA256}  /tmp/sprout.zip" | sha256sum -c - \
    && unzip -q /tmp/sprout.zip -d /tmp/sprout \
    && mkdir -p /opt/sprout \
    && cp -r /tmp/sprout/*/linux/sprout /tmp/sprout/*/linux/bin /opt/sprout/ \
    && cp /tmp/sprout/*/LICENSE.txt /tmp/sprout/*/THIRD-PARTY-NOTICES.txt /opt/sprout/ \
    && rm -rf /tmp/sprout /tmp/sprout.zip /opt/sprout/bin/sprout-x64-gpu \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin horus

ENV HOME=/tmp
USER 10001
EXPOSE 8080
ENTRYPOINT ["/opt/sprout/sprout"]
