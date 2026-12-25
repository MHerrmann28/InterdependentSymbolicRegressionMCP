# InterdependentSymbolicRegressionMCP
This project lets Claude execute the Interdependent Symbolic Regression framework, available at ..., to search for two coupled symbolic expressions for the given data.
Additionally, Claude can search and store encountered datapoints and expressions in a local database either to fully skip the framework or to suggest similar expression pairs.

## Tools
* **check_isr_ready**: Checks whether the ISR fit-function server is reachable and ready to accept jobs.
* **submit_regression_by_points**: Starts a regression run on sample points passed as arguments and returns a job id.
* **submit_regression_by_path**: Starts a regression run on sample points loaded from a file and returns a job id.
* **get_job_status**: Returns the status, and once finished the result, of a submitted job.
* **list_jobs**: Lists all jobs of the current session with their last known state.

## Prompts

## Requirements
### Packages
### Framework