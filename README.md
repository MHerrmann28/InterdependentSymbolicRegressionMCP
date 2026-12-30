# InterdependentSymbolicRegressionMCP
[![Tests](https://github.com/MHerrmann28/InterdependentSymbolicRegressionMCP/actions/workflows/tests.yml/badge.svg)](https://github.com/MHerrmann28/InterdependentSymbolicRegressionMCP/actions/workflows/tests.yml)

An [MCP](https://modelcontextprotocol.io) server that lets AI agents such as Claude run the
[Interdependent Symbolic Regression (ISR)](https://github.com/MHerrmann28/InterdependentSymbolicRegression)
framework: hand it sample points, and it searches for the two coupled formulas behind them.

> **You:** Find the formulas behind `example.txt`.
>
> **Claude** calls `submit_regression_by_path`, polls `get_job_status`, and answers:
> f(x) = x, and g(x, f) = 4.306 · f(x) − x (NRMSE 2·10⁻¹⁴).

The whole stack (ISR API and MCP server) starts with one `docker compose` command, on CPU or GPU,
or with a built-in mock ISR that needs neither the 13 GB image nor the model weights.

## What ISR is

In *interdependent* symbolic regression, two expressions are discovered together, and one depends on
the other: an independent expression **f(x)** and a dependent expression **g(x, f(x))**. They cannot be
recovered separately, and their roles are not interchangeable. The ISR framework solves this with a
cooperative dual-agent Monte Carlo Tree Search guided by graph neural networks. It is the official
implementation of the paper *"Interdependent Symbolic Regression via Cooperative Dual-Agent Monte Carlo
Tree Search with Graph Neural Network Guidance"*, and serves its models over a small FastAPI service.

The input is two sets of samples:

| Dataset | Contents |
|---|---|
| `X0`, `y0` | samples of the independent function: x and f(x) |
| `X1`, `y1` | samples of the dependent function: x′ and g(x′, f(x′)) |

The result holds three candidate pairs (`combined`, `mcts`, `rollout`), each with `f`, `g` and its
NRMSE. In the formulas, `x_1` stands for x and, in g, `x_0` stands for f(x).

## Architecture

```mermaid
flowchart LR
    agent["AI agent<br/>(Claude Code, Claude Desktop, ...)"]
    subgraph stack["docker compose stack"]
        mcp["MCP server<br/>this repository<br/>:8001/mcp"]
        isr["ISR fit-function API<br/>FastAPI, PyTorch<br/>:8000 (internal only)"]
        check["checkpoints<br/>pre-flight check"]
    end
    data[("samples<br/>read-only /data")]
    weights[("model weights<br/>read-only")]

    agent -- "MCP over streamable HTTP<br/>(or stdio)" --> mcp
    mcp -- "REST: /ready, /v1/fits" --> isr
    mcp --- data
    check --- weights
    isr --- weights
```

- The **MCP server** (`server/isr_server.py`, built on the MCP Python SDK) exposes the ISR API as five
  tools, validates all input before anything reaches the ISR, and translates every failure into a
  structured error the agent can act on.
- The **ISR API** runs fits one at a time in a worker process and reports `/ready` only once both
  neural networks are loaded.
- The **checkpoints** service checks that the weights are present and stops start-up with a clear
  message if they are not.

## Quickstart

You need Docker with Compose 2.24 or newer. All commands run from the repository root.

### Try it without the ISR (mock)

```sh
docker compose -f docker/compose.yaml -f docker/compose.mock.yaml up -d --wait
```

This replaces the ISR with `server/mock_isr.py`, which answers like the real API and finishes every
job after 3 seconds with a fixed result.

### Run the real ISR

1. Download `IndModel.pth` and `DepModel.pth` from
   [Hugging Face](https://huggingface.co/HerMorTU/InterdependentSymbolicRegression/tree/main) into
   `checkpoints/`, or point to them in `docker/.env` (see `docker/.env.example`):
   ```sh
   ISR_CHECKPOINTS=/absolute/path/to/checkpoints
   ```
2. Start the stack. The first start builds the ISR image from its GitHub repository, which takes a while.
   ```sh
   docker compose -f docker/compose.yaml up -d --wait                              # CPU
   docker compose -f docker/compose.yaml -f docker/compose.gpu.yaml up -d --wait   # NVIDIA GPU
   ```
   A fit of the example data takes about three minutes.

To use your own samples, set `ISR_DATA` in `docker/.env` to their folder. It is mounted read-only at
`/data`, and it is the only place the server reads files from.

### Connect an agent

**Claude Code**, over HTTP:

```sh
claude mcp add --transport http isr http://127.0.0.1:8001/mcp
```

**Claude Desktop** or any other client that starts servers over stdio: run the MCP image as a one-off
container on the stack's network. Add this to the client's MCP configuration:

```json
{
  "mcpServers": {
    "isr": {
      "command": "docker",
      "args": ["run", "-i", "--rm", "--network", "isr_default",
               "-e", "ISR_API_URL=http://isr-fitfunc:8000",
               "-v", "/absolute/path/to/samples:/data:ro",
               "isr-mcp"]
    }
  }
}
```

Then ask the agent to check whether the ISR is ready and to fit `example.txt`.

## Tools

| Tool | What it does |
|---|---|
| `check_isr_ready` | Checks whether the ISR is reachable and has loaded its models. |
| `submit_regression_by_points` | Starts a fit on sample points passed as arguments (`X_0`, `y_0`, `X_1`, `y_1`) and returns a job id. |
| `submit_regression_by_path` | Starts a fit on samples loaded from a file in the data directory and returns a job id. |
| `get_job_status` | Returns a job's state (`queued`, `running`, `done`, `failed`) and, once done, its result. |
| `list_jobs` | Lists the jobs submitted or queried through this server, with their last known state. |

Supported sample files: `.json`, `.jsonl`/`.ndjson`, `.csv`/`.tsv`, `.txt`, `.npy`, `.npz` and
`.pt`/`.pth`/`.bin`, holding either `X0`, `y0`, `X1`, `y1` or the API layout
`points_ind = [X0, y0]`, `points_dep = [X1, y1]`. A `.npy` file holds one plain numeric array with
the four rows (details in `utils/sample_loader.py`).

A finished job, as `get_job_status` returns it (shortened):

```json
{
  "job_id": "292c1fb22e024125a9fa1d06479131ae",
  "job_status": "done",
  "body": {
    "state": "done",
    "result": {
      "combined": {"f": "x_1", "g": "4.306000343517545*x_0 - x_1", "nrmse": 2.0e-14},
      "mcts":     {"f": "-3.708e-10*x_1**3 + x_1", "g": "0.306*x_1 + 3*x_0", "nrmse": 6.7e-09},
      "rollout":  {"f": "x_1", "g": "4.306000343517545*x_0 - x_1", "nrmse": 2.0e-14}
    }
  }
}
```

Failures come back as data, not exceptions, so the agent can react to them:
`{"error": "forbidden_path", "detail": "..."}`. The error codes are `invalid_input`,
`forbidden_path`, `invalid_job_id`, `timeout`, `unreachable`, `http_error` and `invalid_body`.

## Security and design decisions

- **File access is confined to the data directory.** `submit_regression_by_path` resolves every path,
  including symlinks, and refuses anything outside `ISR_DATA_DIR`. A prompt-injected agent cannot read
  other files. The directory is mounted read-only, and no file is ever unpickled: `.npy`/`.npz`
  are loaded with `allow_pickle=False` and PyTorch files with `weights_only=True`, so a planted data
  file cannot run code.
- **DNS rebinding protection is always on.** The MCP SDK only enables it when listening on localhost.
  In a container the server listens on `0.0.0.0`, so it is switched on explicitly, and requests with a
  foreign `Host` or `Origin` header are rejected (421 and 403). Without it, any web page open in the
  user's browser could call the tools.
- **Nothing is exposed beyond localhost.** The MCP port is published on `127.0.0.1` only, and the ISR
  API has no published port at all.
- **Input is validated before it reaches the ISR:** equal lengths per dataset, finite numbers only,
  job ids must be UUIDs.
- **Failures are honest.** If the weights are missing, start-up stops right away with a message
  saying where to get them. If the ISR cannot load its models, `/ready` stays unavailable instead of
  accepting jobs that would never finish.
- **Containers run as non-root users.**
- **Dependencies are pinned and kept current.** Exact versions are locked with `uv`. Dependabot opens
  weekly pull requests for Python packages, the base image and the GitHub Actions, and CI checks
  that the lock files match their inputs.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ISR_API_URL` | `http://isr-fitfunc:8000` | Base URL of the ISR API. |
| `ISR_DATA_DIR` | unset (`/data` in the image) | The only directory sample files are read from. Unset disables file access. |
| `MCP_TRANSPORT` | `stdio` (`http` in compose) | `stdio` or `http` (streamable HTTP at `/mcp`). |
| `MCP_HOST` | `127.0.0.1` (`0.0.0.0` in the image) | Interface to listen on in HTTP mode. |
| `MCP_PORT` | `8001` | Port in HTTP mode. |
| `MCP_ALLOWED_HOSTS` | `127.0.0.1:*,localhost:*,[::1]:*` | `Host` values accepted in HTTP mode, comma-separated. |

In HTTP mode, `GET /health` returns `{"status": "ok"}` for health checks. For compose, `docker/.env`
sets `ISR_CHECKPOINTS` (model weights) and `ISR_DATA` (samples).

## Development

Python 3.11 or newer.

```sh
pip install -r requirements/dev.txt
python -m pytest
```

The tests use an in-process mock of the ISR API, so they need neither Docker nor the model weights. To
run them inside the image instead:

```sh
docker build -f docker/Dockerfile -t isr-mcp .
docker run --rm -v "$PWD:/isr_mcp" --entrypoint sh isr-mcp \
  -c "pip install -q --user -r requirements/dev.txt && python -m pytest -p no:cacheprovider"
```

`tests/test_compose_stack.py` drives a running stack end to end and is skipped unless `ISR_MCP_URL`
is set:

```sh
docker compose -f docker/compose.yaml -f docker/compose.mock.yaml up -d --build --wait
ISR_MCP_URL=http://127.0.0.1:8001/mcp python -m pytest tests/test_compose_stack.py -v
```

Dependencies are declared in `requirements/base.in` and `requirements/dev.in`. After changing them,
regenerate the lock files with `sh requirements/lock.sh`.

On every push and pull request, CI runs:
- the tests on Python 3.11, 3.12 and 3.13
- a check that the lock files are up to date
- the tests inside the Docker image
- the mock compose stack with the end-to-end test

### Project layout

```
server/isr_server.py     MCP server and its tools
server/mock_isr.py       mock ISR API (used by the tests and the compose mock)
utils/                   sample loading, response shapes, transport configuration
docker/                  Dockerfile, compose files, .env.example
requirements/            dependency inputs (*.in) and lock files (*.txt)
tests/                   pytest suite
example_data/            example samples
```

## Roadmap

- **Authentication**, so that several users can share one server without seeing each other's jobs.
  At the moment all clients of an HTTP server share one job list.
- **A vector database** of past fits, both local and inside the ISR, to answer repeated requests
  without a new fit and to suggest similar expression pairs.
- **A storage policy per request**: store nothing, store locally (the ISR returns the embeddings), or
  store in the ISR's global database.
- Structured output for `list_jobs`, and a size limit for sample files.

## License

[MIT](LICENSE)
