FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<2.11' && pip install --no-cache-dir .
COPY assets ./assets
USER 10001
# Keep loopback by default; bind explicitly and add appropriate protection in an external deployment.
CMD ["python", "-m", "inference_lab", "serve"]
