# The Space web demo. Other images should use a distinct name, e.g. deploy/Dockerfile.envhub.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt requirements-demo.txt ./
RUN pip install --no-cache-dir -r requirements-demo.txt
COPY --chown=user:user . .
USER user
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["python", "app.py"]
