# InterdependentSymbolicRegressionMCP
[![Tests](https://github.com/MHerrmann28/InterdependentSymbolicRegressionMCP/actions/workflows/tests.yml/badge.svg)](https://github.com/MHerrmann28/InterdependentSymbolicRegressionMCP/actions/workflows/tests.yml)

This project lets AI Agents execute the Interdependent Symbolic Regression framework, available at [ISR](https://github.com/MHerrmann28/InterdependentSymbolicRegression), to search for two coupled symbolic expressions for the given data.
Additionally, AI Agents can search and store encountered datapoints and expressions in a local database either to fully skip the framework or to suggest similar expression pairs.

## Tools
* **check_isr_ready**: Checks whether the ISR fit-function server is reachable and ready to accept jobs.
* **submit_regression_by_points**: Starts a regression run on sample points passed as arguments and returns a job id.
* **submit_regression_by_path**: Starts a regression run on sample points loaded from a file and returns a job id. Only files inside the data directory `ISR_DATA_DIR` (`/data` in the Docker image) can be read; mount your samples there read-only, e.g. `docker run -i --rm -v "/path/to/samples:/data:ro" isr-mcp`.
* **get_job_status**: Returns the status, and once finished the result, of a submitted job.
* **list_jobs**: Lists all jobs of the current session with their last known state.

## Prompts

## Requirements
### Packages
### Framework