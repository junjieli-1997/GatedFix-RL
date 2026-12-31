FROM python:3.11-slim-bookworm
RUN python -m pip install --no-cache-dir numpy==2.3.5 requests==2.32.5
USER 65534:65534
WORKDIR /tmp
