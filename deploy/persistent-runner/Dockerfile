FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git python3.12 python3.12-dev python3.12-venv \
    libegl1 libgl1 libglfw3 libosmesa6 libx11-6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/venv

WORKDIR /app
COPY requirements-base.txt pyproject.toml ./
RUN pip install --upgrade pip setuptools wheel \
    && pip install -r requirements-base.txt "brian2>=2.10,<2.11" \
    && pip install "https://github.com/genn-team/genn/archive/refs/tags/5.4.0.zip" \
    && git clone https://github.com/NeLy-EPFL/flygym.git /opt/flygym \
    && git -C /opt/flygym checkout 38c8ec61034cd59bc5ba0de20688d4a3c0000d60 \
    && pip install --editable /opt/flygym

COPY . /app
RUN pip install --no-deps --editable /app \
    && mkdir -p /var/lib/flybrain/jobs /data

EXPOSE 8080
CMD ["uvicorn", "flybrain.persistent_service:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
