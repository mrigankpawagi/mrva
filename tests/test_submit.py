import json
import pathlib
import types
import unittest.mock

import httpx
import pytest

from mrva import gh
from mrva.commands import submit
from mrva.main import parse_args


# --- Tests for gh.Client methods ---


async def test_get_repo_id_delegates_to_get_repo():
    """Test that get_repo_id delegates to get_repo by splitting owner/repo."""
    async with gh.Client(
        token="fake_token", base_url="https://api.github.com", timeout=None
    ) as client:
        client.client.get = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200, json={"id": 12345, "full_name": "owner/repo"}
            )
        )
        response = await client.get_repo_id("owner/repo")

    assert response.status_code == 200
    assert response.json()["id"] == 12345
    assert response.json()["full_name"] == "owner/repo"
    # get_repo_id delegates to get_repo which calls /repos/{owner}/{repo}
    client.client.get.assert_called_once_with("/repos/owner/repo")


async def test_submit_variant_analysis():
    async with gh.Client(
        token="fake_token", base_url="https://api.github.com", timeout=None
    ) as client:
        client.client.post = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )
        response = await client.submit_variant_analysis(
            controller_repo_id=12345,
            language="python",
            query_pack_base64="cGFjaw==",
            action_repo_ref="develop",
            repositories=[{"id": 99, "nwo": "owner/repo1"}],
            repository_lists=["my-list"],
            repository_owners=["my-org"],
        )

    assert response.status_code == 201
    assert response.json()["id"] == 42
    client.client.post.assert_called_once_with(
        "/repositories/12345/code-scanning/codeql/variant-analyses",
        json={
            "action_repo_ref": "develop",
            "language": "python",
            "query_pack": "cGFjaw==",
            "repositories": [{"id": 99, "nwo": "owner/repo1"}],
            "repository_lists": ["my-list"],
            "repository_owners": ["my-org"],
        },
    )


async def test_submit_variant_analysis_defaults_to_main():
    """Test that action_repo_ref defaults to 'main' when not specified."""
    async with gh.Client(
        token="fake_token", base_url="https://api.github.com", timeout=None
    ) as client:
        client.client.post = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )
        response = await client.submit_variant_analysis(
            controller_repo_id=12345,
            language="python",
            query_pack_base64="cGFjaw==",
            repositories=[{"id": 99, "nwo": "owner/repo1"}],
        )

    assert response.status_code == 201
    call_json = client.client.post.call_args[1]["json"]
    assert call_json["action_repo_ref"] == "main"


async def test_get_variant_analysis():
    async with gh.Client(
        token="fake_token", base_url="https://api.github.com", timeout=None
    ) as client:
        client.client.get = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [],
                },
            )
        )
        response = await client.get_variant_analysis(12345, 42)

    assert response.status_code == 200
    assert response.json()["status"] == "succeeded"
    client.client.get.assert_called_once_with(
        "/repositories/12345/code-scanning/codeql/variant-analyses/42"
    )


async def test_get_variant_analysis_repo_result():
    async with gh.Client(
        token="fake_token", base_url="https://api.github.com", timeout=None
    ) as client:
        client.client.get = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "repository": {"id": 99, "full_name": "owner/target"},
                    "artifact_url": "https://example.com/artifact.zip",
                },
            )
        )
        response = await client.get_variant_analysis_repo_result(12345, 42, 99)

    assert response.status_code == 200
    assert response.json()["artifact_url"] == "https://example.com/artifact.zip"
    client.client.get.assert_called_once_with(
        "/repositories/12345/code-scanning/codeql/variant-analyses/42/repositories/99"
    )


# --- Tests for submit command ---


async def test_submit_main_resolves_repos_to_objects(tmp_path):
    """Test that --repo values are resolved to objects with id and nwo."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=["owner/target1"],
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        # get_repo_id called for controller and for target repo
        mock_client.get_repo_id = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}),
                httpx.Response(200, json={"id": 99, "full_name": "owner/target1"}),
            ]
        )

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [],
                },
            )
        )

        result = await submit.main(args, [])

    assert result == 0
    # Verify submit_variant_analysis was called with resolved objects
    call_kwargs = mock_client.submit_variant_analysis.call_args[1]
    assert call_kwargs["repositories"] == [{"id": 99, "nwo": "owner/target1"}]


async def test_submit_main_success(tmp_path):
    """Test the full success flow of the submit command."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=["owner/target1"],
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]), \
         unittest.mock.patch("mrva.commands.submit.retry_download", new_callable=unittest.mock.AsyncMock) as mock_download:

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        mock_client.get_repo_id = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}),
                httpx.Response(200, json={"id": 99, "full_name": "owner/target1"}),
            ]
        )

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [
                        {
                            "repository": {
                                "id": 99,
                                "full_name": "owner/target1",
                            },
                            "analysis_status": "succeeded",
                        }
                    ],
                },
            )
        )

        mock_client.get_variant_analysis_repo_result = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "repository": {"id": 99, "full_name": "owner/target1"},
                    "artifact_url": "https://objects.githubusercontent.com/artifact.sarif",
                },
            )
        )

        mock_download.return_value = httpx.Response(200, content=b'{"runs": []}')

        result = await submit.main(args, [])

    assert result == 0
    assert output_dir.exists()
    sarif_file = output_dir / "owner-target1.sarif"
    assert sarif_file.exists()
    assert sarif_file.read_bytes() == b'{"runs": []}'
    # Verify artifact download was called with external URL (no auth client)
    mock_download.assert_called_once_with(
        "https://objects.githubusercontent.com/artifact.sarif"
    )


async def test_submit_main_bundle_failure(tmp_path):
    """Test that bundle failure returns 1."""
    output_dir = tmp_path / "results"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=["owner/target1"],
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir:

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        mock_run.return_value = unittest.mock.Mock(returncode=1)

        result = await submit.main(args, [])

    assert result == 1


async def test_submit_main_analysis_failed(tmp_path):
    """Test that a failed variant analysis returns 1."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=["owner/target1"],
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        mock_client.get_repo_id = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}),
                httpx.Response(200, json={"id": 99, "full_name": "owner/target1"}),
            ]
        )

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "failed",
                },
            )
        )

        result = await submit.main(args, [])

    assert result == 1


async def test_submit_main_polling_timeout(tmp_path):
    """Test that polling times out after max_wait seconds."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=["owner/target1"],
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=60,
        output_dir=output_dir,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 100]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        mock_client.get_repo_id = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}),
                httpx.Response(200, json={"id": 99, "full_name": "owner/target1"}),
            ]
        )

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        # This should never be called because the timeout check happens first
        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200, json={"id": 42, "status": "in_progress"}
            )
        )

        result = await submit.main(args, [])

    assert result == 1


async def test_submit_main_polling_transition(tmp_path):
    """Test that polling transitions from in_progress to succeeded."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=["owner/target1"],
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1, 2]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        mock_client.get_repo_id = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}),
                httpx.Response(200, json={"id": 99, "full_name": "owner/target1"}),
            ]
        )

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(
                    200, json={"id": 42, "status": "in_progress"}
                ),
                httpx.Response(
                    200,
                    json={
                        "id": 42,
                        "status": "succeeded",
                        "scanned_repositories": [],
                    },
                ),
            ]
        )

        result = await submit.main(args, [])

    assert result == 0
    assert mock_client.get_variant_analysis.call_count == 2


async def test_retry_download_uses_unauthenticated_client():
    """Test that retry_download uses a separate unauthenticated client."""
    with unittest.mock.patch("httpx.AsyncClient") as mock_client_cls:
        mock_client_instance = unittest.mock.AsyncMock()
        mock_client_cls.return_value = mock_client_instance
        mock_client_instance.__aenter__ = unittest.mock.AsyncMock(
            return_value=mock_client_instance
        )
        mock_client_instance.__aexit__ = unittest.mock.AsyncMock(return_value=False)
        mock_client_instance.get = unittest.mock.AsyncMock(
            return_value=httpx.Response(200, content=b"sarif-data")
        )

        result = await submit.retry_download("https://objects.githubusercontent.com/artifact")

    assert result is not None
    assert result.content == b"sarif-data"
    # Verify a new AsyncClient was created without auth
    mock_client_cls.assert_called_once_with()
    mock_client_instance.get.assert_called_once_with(
        "https://objects.githubusercontent.com/artifact", follow_redirects=True
    )


def test_submit_parse_args_requires_target():
    """Test that parse_args errors when no target is specified."""
    with pytest.raises(SystemExit):
        parse_args([
            "submit",
            "--token", "fake",
            "--controller-repo", "owner/controller",
            "-l", "python",
            "--output-dir", "/tmp/out",
            "./query",
        ])


async def test_retry_download_retries_on_5xx():
    """Test that retry_download retries on 5xx responses with backoff."""
    with unittest.mock.patch("httpx.AsyncClient") as mock_client_cls, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock) as mock_sleep:
        mock_client_instance = unittest.mock.AsyncMock()
        mock_client_cls.return_value = mock_client_instance
        mock_client_instance.__aenter__ = unittest.mock.AsyncMock(
            return_value=mock_client_instance
        )
        mock_client_instance.__aexit__ = unittest.mock.AsyncMock(return_value=False)
        mock_client_instance.get = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(503),
                httpx.Response(503),
                httpx.Response(200, content=b"sarif-data"),
            ]
        )

        result = await submit.retry_download("https://example.com/artifact")

    assert result is not None
    assert result.content == b"sarif-data"
    assert mock_client_instance.get.call_count == 3
    # Verify backoff was applied for retryable errors
    assert mock_sleep.call_count == 2
    mock_sleep.assert_any_call(2)
    mock_sleep.assert_any_call(4)


async def test_retry_download_retries_on_429():
    """Test that retry_download retries on 429 (rate limit) responses."""
    with unittest.mock.patch("httpx.AsyncClient") as mock_client_cls, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock) as mock_sleep:
        mock_client_instance = unittest.mock.AsyncMock()
        mock_client_cls.return_value = mock_client_instance
        mock_client_instance.__aenter__ = unittest.mock.AsyncMock(
            return_value=mock_client_instance
        )
        mock_client_instance.__aexit__ = unittest.mock.AsyncMock(return_value=False)
        mock_client_instance.get = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(429),
                httpx.Response(200, content=b"data"),
            ]
        )

        result = await submit.retry_download("https://example.com/artifact")

    assert result is not None
    assert result.content == b"data"
    assert mock_client_instance.get.call_count == 2
    mock_sleep.assert_called_once_with(2)


async def test_retry_download_returns_none_on_4xx():
    """Test that retry_download returns None immediately on non-retryable 4xx."""
    with unittest.mock.patch("httpx.AsyncClient") as mock_client_cls, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock) as mock_sleep:
        mock_client_instance = unittest.mock.AsyncMock()
        mock_client_cls.return_value = mock_client_instance
        mock_client_instance.__aenter__ = unittest.mock.AsyncMock(
            return_value=mock_client_instance
        )
        mock_client_instance.__aexit__ = unittest.mock.AsyncMock(return_value=False)
        mock_client_instance.get = unittest.mock.AsyncMock(
            return_value=httpx.Response(404)
        )

        result = await submit.retry_download("https://example.com/artifact")

    assert result is None
    # Should not retry on non-retryable 4xx
    assert mock_client_instance.get.call_count == 1
    mock_sleep.assert_not_called()


async def test_retry_download_exhausts_retries_on_persistent_5xx():
    """Test that retry_download returns None after exhausting retries on 5xx."""
    with unittest.mock.patch("httpx.AsyncClient") as mock_client_cls, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock) as mock_sleep:
        mock_client_instance = unittest.mock.AsyncMock()
        mock_client_cls.return_value = mock_client_instance
        mock_client_instance.__aenter__ = unittest.mock.AsyncMock(
            return_value=mock_client_instance
        )
        mock_client_instance.__aexit__ = unittest.mock.AsyncMock(return_value=False)
        mock_client_instance.get = unittest.mock.AsyncMock(
            return_value=httpx.Response(503)
        )

        result = await submit.retry_download("https://example.com/artifact")

    assert result is None
    assert mock_client_instance.get.call_count == 3
    assert mock_sleep.call_count == 3


async def test_submit_uses_controller_default_branch(tmp_path):
    """Test that submit uses the controller repo's default_branch for action_repo_ref."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=["owner/target1"],
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        # Controller repo has "master" as its default branch
        mock_client.get_repo_id = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "master"}),
                httpx.Response(200, json={"id": 99, "full_name": "owner/target1"}),
            ]
        )

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [],
                },
            )
        )

        result = await submit.main(args, [])

    assert result == 0
    # Verify action_repo_ref was set to the controller's default branch
    call_kwargs = mock_client.submit_variant_analysis.call_args[1]
    assert call_kwargs["action_repo_ref"] == "master"


async def test_submit_resolves_repos_concurrently(tmp_path):
    """Test that multiple --repo values are resolved concurrently via gather."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=["owner/target1", "owner/target2", "owner/target3"],
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        # First call is controller, then target repos resolved concurrently
        mock_client.get_repo_id = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}),
                httpx.Response(200, json={"id": 101, "full_name": "owner/target1"}),
                httpx.Response(200, json={"id": 102, "full_name": "owner/target2"}),
                httpx.Response(200, json={"id": 103, "full_name": "owner/target3"}),
            ]
        )

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [],
                },
            )
        )

        result = await submit.main(args, [])

    assert result == 0
    # Verify all repos were resolved and submitted
    call_kwargs = mock_client.submit_variant_analysis.call_args[1]
    assert call_kwargs["repositories"] == [
        {"id": 101, "nwo": "owner/target1"},
        {"id": 102, "nwo": "owner/target2"},
        {"id": 103, "nwo": "owner/target3"},
    ]


# --- Tests for submit subcommand targeting strategies ---


async def test_resolve_repos_from_strategy_top(tmp_path):
    """Test that 'top' subcommand resolves repos from search_repos."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=None,
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
        submit_command="top",
        limit=10,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        mock_client.get_repo_id = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}
            )
        )

        # Mock search_repos as an async generator
        async def mock_search_repos(query, limit=0):
            yield [
                {"id": 201, "full_name": "popular/repo1"},
                {"id": 202, "full_name": "popular/repo2"},
            ]

        mock_client.search_repos = mock_search_repos

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [],
                },
            )
        )

        result = await submit.main(args, [])

    assert result == 0
    call_kwargs = mock_client.submit_variant_analysis.call_args[1]
    assert call_kwargs["repositories"] == [
        {"id": 201, "nwo": "popular/repo1"},
        {"id": 202, "nwo": "popular/repo2"},
    ]
    # Strategy repos should not pass lists/owners
    assert call_kwargs["repository_lists"] is None
    assert call_kwargs["repository_owners"] is None


async def test_resolve_repos_from_strategy_org(tmp_path):
    """Test that 'org' subcommand resolves repos from search_repos with org filter."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=None,
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
        submit_command="org",
        target_owner="django",
        limit=100,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        mock_client.get_repo_id = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}
            )
        )

        async def mock_search_repos(query, limit=0):
            # Verify the query includes the org filter
            assert "org:django" in query
            assert "language:python" in query
            yield [
                {"id": 301, "full_name": "django/django"},
                {"id": 302, "full_name": "django/channels"},
            ]

        mock_client.search_repos = mock_search_repos

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [],
                },
            )
        )

        result = await submit.main(args, [])

    assert result == 0
    call_kwargs = mock_client.submit_variant_analysis.call_args[1]
    assert call_kwargs["repositories"] == [
        {"id": 301, "nwo": "django/django"},
        {"id": 302, "nwo": "django/channels"},
    ]


async def test_resolve_repos_from_strategy_query(tmp_path):
    """Test that 'query' subcommand resolves repos from search_repos with custom query."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=None,
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
        submit_command="query",
        search_query="language:python stars:>500",
        limit=100,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        mock_client.get_repo_id = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}
            )
        )

        async def mock_search_repos(query, limit=0):
            assert query == "language:python stars:>500"
            yield [
                {"id": 401, "full_name": "org1/pyrepo"},
            ]

        mock_client.search_repos = mock_search_repos

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [],
                },
            )
        )

        result = await submit.main(args, [])

    assert result == 0
    call_kwargs = mock_client.submit_variant_analysis.call_args[1]
    assert call_kwargs["repositories"] == [
        {"id": 401, "nwo": "org1/pyrepo"},
    ]


async def test_resolve_repos_from_strategy_from_file(tmp_path):
    """Test that 'from-file' subcommand resolves repos from a JSON file."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    # Create a JSON file with repos
    repos_file = tmp_path / "repos.json"
    repos_file.write_text(json.dumps({
        "repositories": ["owner/repo1", "owner/repo2"]
    }))

    import io
    json_file = io.StringIO(repos_file.read_text())

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=None,
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
        submit_command="from-file",
        json_file=json_file,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        # First call for controller, then for from-file repos
        mock_client.get_repo_id = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}),
                httpx.Response(200, json={"id": 501, "full_name": "owner/repo1"}),
                httpx.Response(200, json={"id": 502, "full_name": "owner/repo2"}),
            ]
        )

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [],
                },
            )
        )

        result = await submit.main(args, [])

    assert result == 0
    call_kwargs = mock_client.submit_variant_analysis.call_args[1]
    assert call_kwargs["repositories"] == [
        {"id": 501, "nwo": "owner/repo1"},
        {"id": 502, "nwo": "owner/repo2"},
    ]


async def test_resolve_repos_from_strategy_from_file_resolution_failure(tmp_path):
    """Test that from-file strategy returns 1 when a repo cannot be resolved."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    import io
    json_file = io.StringIO(json.dumps({
        "repositories": ["owner/repo1", "owner/missing"]
    }))

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=None,
        list=None,
        owner=None,
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
        submit_command="from-file",
        json_file=json_file,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        mock_client.get_repo_id = unittest.mock.AsyncMock(
            side_effect=[
                httpx.Response(200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}),
                httpx.Response(200, json={"id": 501, "full_name": "owner/repo1"}),
                httpx.Response(404, json={"message": "Not Found"}),
            ]
        )

        result = await submit.main(args, [])

    assert result == 1


async def test_resolve_repos_no_subcommand_uses_direct_flags(tmp_path):
    """Test that without a subcommand, --repo/--owner/--list are used directly."""
    output_dir = tmp_path / "results"
    pack_content = b"fake-pack-content"

    args = types.SimpleNamespace(
        token="fake_token",
        base_url="https://api.github.com",
        timeout=30,
        controller_repo="owner/controller",
        language="python",
        query="/path/to/query",
        repo=None,
        list=["my-list"],
        owner=["my-org"],
        poll_interval=0,
        max_wait=3600,
        output_dir=output_dir,
        submit_command=None,
    )

    with unittest.mock.patch("subprocess.run") as mock_run, \
         unittest.mock.patch("tempfile.TemporaryDirectory") as mock_tmpdir, \
         unittest.mock.patch("asyncio.sleep", new_callable=unittest.mock.AsyncMock), \
         unittest.mock.patch.object(gh.Client, "__aenter__", return_value=unittest.mock.AsyncMock(spec=gh.Client)), \
         unittest.mock.patch.object(gh.Client, "__aexit__", return_value=False), \
         unittest.mock.patch("mrva.commands.submit._monotonic", side_effect=[0, 1]):

        mock_tmpdir_path = tmp_path / "tmpdir"
        mock_tmpdir_path.mkdir()
        pack_path = mock_tmpdir_path / "pack.tgz"

        mock_tmpdir.return_value.__enter__ = unittest.mock.Mock(
            return_value=str(mock_tmpdir_path)
        )
        mock_tmpdir.return_value.__exit__ = unittest.mock.Mock(return_value=False)

        def create_pack(*a, **kw):
            pack_path.write_bytes(pack_content)
            return unittest.mock.Mock(returncode=0)

        mock_run.side_effect = create_pack

        mock_client = gh.Client.__aenter__.return_value
        mock_client.client = unittest.mock.AsyncMock()

        mock_client.get_repo_id = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200, json={"id": 12345, "full_name": "owner/controller", "default_branch": "main"}
            )
        )

        mock_client.submit_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                201, json={"id": 42, "status": "in_progress"}
            )
        )

        mock_client.get_variant_analysis = unittest.mock.AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 42,
                    "status": "succeeded",
                    "scanned_repositories": [],
                },
            )
        )

        result = await submit.main(args, [])

    assert result == 0
    call_kwargs = mock_client.submit_variant_analysis.call_args[1]
    # Direct flags are passed through when no subcommand is used
    assert call_kwargs["repository_lists"] == ["my-list"]
    assert call_kwargs["repository_owners"] == ["my-org"]
    assert call_kwargs["repositories"] is None


def test_submit_parse_args_with_top_subcommand():
    """Test that parse_args accepts submit with 'top' subcommand."""
    parsed, _ = parse_args([
        "submit",
        "--token", "fake",
        "--controller-repo", "owner/controller",
        "-l", "python",
        "--output-dir", "/tmp/out",
        "./query.ql",
        "top",
        "--limit", "100",
    ])
    assert parsed.command == "submit"
    assert parsed.submit_command == "top"
    assert parsed.limit == 100


def test_submit_parse_args_with_org_subcommand():
    """Test that parse_args accepts submit with 'org' subcommand."""
    parsed, _ = parse_args([
        "submit",
        "--token", "fake",
        "--controller-repo", "owner/controller",
        "-l", "python",
        "--output-dir", "/tmp/out",
        "./query.ql",
        "org",
        "--owner", "django",
    ])
    assert parsed.command == "submit"
    assert parsed.submit_command == "org"
    assert parsed.target_owner == "django"


def test_submit_parse_args_with_query_subcommand():
    """Test that parse_args accepts submit with 'query' subcommand."""
    parsed, _ = parse_args([
        "submit",
        "--token", "fake",
        "--controller-repo", "owner/controller",
        "-l", "python",
        "--output-dir", "/tmp/out",
        "./query.ql",
        "query",
        "--query", "language:python stars:>500",
    ])
    assert parsed.command == "submit"
    assert parsed.submit_command == "query"
    assert parsed.search_query == "language:python stars:>500"


def test_submit_parse_args_with_from_file_subcommand(tmp_path):
    """Test that parse_args accepts submit with 'from-file' subcommand."""
    repos_file = tmp_path / "repos.json"
    repos_file.write_text('{"repositories": ["owner/repo1"]}')

    parsed, _ = parse_args([
        "submit",
        "--token", "fake",
        "--controller-repo", "owner/controller",
        "-l", "python",
        "--output-dir", "/tmp/out",
        "./query.ql",
        "from-file",
        str(repos_file),
    ])
    assert parsed.command == "submit"
    assert parsed.submit_command == "from-file"
    assert parsed.json_file is not None


def test_submit_parse_args_subcommand_does_not_require_direct_flags():
    """Test that a subcommand satisfies the target requirement without --repo/--owner/--list."""
    # Should NOT raise SystemExit
    parsed, _ = parse_args([
        "submit",
        "--token", "fake",
        "--controller-repo", "owner/controller",
        "-l", "python",
        "--output-dir", "/tmp/out",
        "./query.ql",
        "top",
        "--limit", "10",
    ])
    assert parsed.command == "submit"
    assert parsed.submit_command == "top"


def test_submit_parse_args_still_requires_target_without_subcommand():
    """Test that parse_args still errors when no target and no subcommand specified."""
    with pytest.raises(SystemExit):
        parse_args([
            "submit",
            "--token", "fake",
            "--controller-repo", "owner/controller",
            "-l", "python",
            "--output-dir", "/tmp/out",
            "./query.ql",
        ])