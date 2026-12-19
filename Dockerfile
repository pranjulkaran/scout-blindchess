FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python-is-python3 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .

RUN pip install --default-timeout=1000 --no-cache-dir --break-system-packages -r requirements.txt

# Create container user
RUN useradd -m -s /bin/bash appuser && chown -R appuser:appuser /app

# Ensure /tmp has standard sticky-bit permissions for any mapped UID
RUN chmod 1777 /tmp

# Configure runtime isolation paths
ENV PYTHONPATH="/app"
ENV PYTHONUSERBASE="/tmp/.local"
ENV PATH="/tmp/.local/bin:/home/appuser/.local/bin:${PATH}"
ENV PIP_BREAK_SYSTEM_PACKAGES="1"

USER appuser
CMD ["/bin/bash"]