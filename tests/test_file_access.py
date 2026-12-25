"""
Security tests: submit_regression_by_path may only read files inside the data directory (ISR_DATA_DIR).

The path comes from the model, and a prompt injection can choose it. A file the server reads can leak
back to the model, e.g. through a parse error that quotes the file's content.
"""
import pytest

SECRET = "TOP SECRET CONTENT"


@pytest.fixture
def layout(tmp_path):
    """
    tmp_path/
        data/                     <- the data directory
            samples.json            allowed
            sub/samples.json        allowed
            link_to_secret.txt      symlink pointing outside the data directory
        data_evil/secret.txt      sibling whose name starts with "data"
        secret.txt                outside the data directory
    """
    data = tmp_path / "data"
    (data / "sub").mkdir(parents=True)
    samples = '{"X0": [1, 2], "y0": [3, 4], "X1": [5], "y1": [6]}'
    (data / "samples.json").write_text(samples)
    (data / "sub" / "samples.json").write_text(samples)

    (tmp_path / "secret.txt").write_text(SECRET)
    (tmp_path / "data_evil").mkdir()
    (tmp_path / "data_evil" / "secret.txt").write_text(SECRET)
    (data / "link_to_secret.txt").symlink_to(tmp_path / "secret.txt")
    return tmp_path


@pytest.fixture
def server(layout, fake_isr, make_server):
    return make_server(fake_isr.url, data_dir=layout / "data")


@pytest.mark.parametrize("path", [
    pytest.param("samples.json", id="relative"),
    pytest.param("sub/samples.json", id="subdirectory"),
    pytest.param("sub/../samples.json", id="dotdot-staying-inside"),
])
def test_files_inside_the_data_directory_are_read(server, fake_isr, path):
    result = server.submit_regression_by_path(path)
    assert result["job_status"] == "queued"
    assert len(fake_isr.requests) == 1


def test_absolute_path_inside_the_data_directory_is_read(server, layout):
    result = server.submit_regression_by_path(str(layout / "data" / "samples.json"))
    assert result["job_status"] == "queued"


@pytest.mark.parametrize("make_path", [
    pytest.param(lambda root: "../secret.txt", id="dotdot"),
    pytest.param(lambda root: "sub/../../secret.txt", id="dotdot-via-subdirectory"),
    pytest.param(lambda root: str(root / "secret.txt"), id="absolute-outside"),
    pytest.param(lambda root: "/etc/passwd", id="system-file"),
    pytest.param(lambda root: "../data_evil/secret.txt", id="sibling-with-same-prefix"),
    pytest.param(lambda root: "link_to_secret.txt", id="symlink-escape"),
])
def test_files_outside_the_data_directory_are_refused(server, fake_isr, layout, make_path):
    result = server.submit_regression_by_path(make_path(layout))

    assert result["error"] == "forbidden_path"
    assert SECRET not in str(result)      # nothing of the file reaches the model
    assert fake_isr.requests == []        # nor the ISR server


def test_file_access_is_disabled_without_data_directory(fake_isr, make_server, layout):
    server = make_server(fake_isr.url, data_dir=None)
    result = server.submit_regression_by_path(str(layout / "data" / "samples.json"))

    assert result["error"] == "forbidden_path"
    assert "ISR_DATA_DIR" in result["detail"]
    assert fake_isr.requests == []
