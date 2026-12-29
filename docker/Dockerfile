# Build from the repository root (the build context is the whole repository):
#   docker build -f docker/Dockerfile -t isr-mcp .
# or use the compose files next to this one.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/isr_mcp

WORKDIR /isr_mcp

COPY requirements/base.txt requirements/
RUN pip install -r requirements/base.txt


ARG UID=1000
ARG GID=1000
RUN groupadd --gid ${GID} mcpuser \
 && useradd --uid ${UID} --gid ${GID} --create-home --shell /usr/sbin/nologin mcpuser \
 && chown mcpuser:mcpuser /isr_mcp

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY --chown=mcpuser:mcpuser . .

# submit_regression_by_path only reads files inside ISR_DATA_DIR. The image ships the example
# data there (owned by root, so read-only for mcpuser); mount your own data over it read-only:
#   docker run -i --rm -v "/path/to/samples:/data:ro" isr-mcp
ENV ISR_DATA_DIR=/data
COPY example_data /data

# Transport: stdio by default (`docker run -i`). With MCP_TRANSPORT=http the server listens on
# port 8001 inside the container; publish it to localhost only, as it has no authentication yet:
#   docker run -d -e MCP_TRANSPORT=http -p 127.0.0.1:8001:8001 isr-mcp
ENV MCP_TRANSPORT=stdio \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=8001
EXPOSE 8001

USER mcpuser

ENTRYPOINT ["python", "server/isr_server.py"]
