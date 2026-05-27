import asyncio
import base64
import json
import logging
import pathlib
import subprocess
import sys
import tempfile
import time

import httpx

from mrva import gh

logger = logging.getLogger(__name__)


def _monotonic():
    """Wrapper around time.monotonic for testability."""
    return time.monotonic()


async def _resolve_repos_from_strategy(client, args):
    """Resolve repositories from a submit subcommand strategy.

    Returns a list of {"id": N, "nwo": "owner/repo"} objects suitable
    for the variant analysis API's repositories field.
    """
    submit_command = getattr(args, "submit_command", None)
    if not submit_command:
        return None

    if submit_command == "top":
        query = f"language:{args.language}"
        repo_pages = client.search_repos(query, limit=args.limit)
    elif submit_command == "org":
        query = f"org:{args.target_owner} language:{args.language}"
        repo_pages = client.search_repos(query, limit=args.limit)
    elif submit_command == "query":
        repo_pages = client.search_repos(args.search_query, limit=args.limit)
    elif submit_command == "from-file":
        data = json.load(args.json_file)
        repo_nwos = data["repositories"]
        # Resolve all repos concurrently to get their IDs
        responses = await asyncio.gather(
            *(client.get_repo_id(nwo) for nwo in repo_nwos)
        )
        repositories = []
        for nwo, resp in zip(repo_nwos, responses):
            if resp.status_code != httpx.codes.OK:
                logger.error("Could not resolve repo %s", nwo)
                return None
            repo_data = resp.json()
            repositories.append({"id": repo_data["id"], "nwo": nwo})
        return repositories
    else:
        raise Exception(f"Unknown submit command {submit_command}")

    # For search-based strategies (top, org, query), collect all pages
    repositories = []
    async for repo_page in repo_pages:
        for repo in repo_page:
            repositories.append({
                "id": repo["id"],
                "nwo": repo["full_name"],
            })

    return repositories


async def main(args, argv):
    # 1. Bundle query pack using codeql
    with tempfile.TemporaryDirectory() as tmpdir:
        pack_path = pathlib.Path(tmpdir) / "pack.tgz"
        command = [
            "codeql",
            "pack",
            "bundle",
            "--mrva",
            "-o",
            str(pack_path),
            args.query,
        ]
        logger.info("Bundling query pack: %s", command)
        process = subprocess.run(command, stdout=sys.stdout, stderr=sys.stderr)
        if process.returncode != 0:
            logger.error("Failed to bundle query pack")
            return 1

        # 2. Base64-encode the pack
        pack_data = pack_path.read_bytes()
        pack_base64 = base64.b64encode(pack_data).decode("ascii")

    # 3. Submit to GitHub API
    async with gh.Client(args.token, args.base_url, args.timeout) as client:
        # Get controller repo ID
        owner_repo = args.controller_repo
        resp = await client.get_repo_id(owner_repo)
        if resp.status_code != httpx.codes.OK:
            logger.error("Could not get controller repo info for %s", owner_repo)
            return 1
        controller_data = resp.json()
        controller_repo_id = controller_data["id"]
        controller_default_branch = controller_data.get("default_branch", "main")
        logger.info("Controller repo %s has ID %d", owner_repo, controller_repo_id)

        # Resolve repos from subcommand strategy if provided
        strategy_repos = await _resolve_repos_from_strategy(client, args)
        if strategy_repos is None and getattr(args, "submit_command", None):
            # Strategy resolution failed (error already logged)
            return 1

        # Resolve --repo values to objects with id and nwo concurrently
        repositories = None
        if strategy_repos is not None:
            repositories = strategy_repos
        elif args.repo:
            repo_responses = await asyncio.gather(
                *(client.get_repo_id(repo_nwo) for repo_nwo in args.repo)
            )
            repositories = []
            for repo_nwo, repo_resp in zip(args.repo, repo_responses):
                if repo_resp.status_code != httpx.codes.OK:
                    logger.error("Could not resolve repo %s", repo_nwo)
                    return 1
                repo_data = repo_resp.json()
                repositories.append({"id": repo_data["id"], "nwo": repo_nwo})

        # Submit variant analysis
        # When a subcommand strategy is used, repos are fully resolved
        # and we don't pass repository_lists or repository_owners.
        if strategy_repos is not None:
            submit_lists = None
            submit_owners = None
        else:
            submit_lists = getattr(args, "list", None)
            submit_owners = args.owner

        resp = await client.submit_variant_analysis(
            controller_repo_id=controller_repo_id,
            language=args.language,
            query_pack_base64=pack_base64,
            action_repo_ref=controller_default_branch,
            repositories=repositories,
            repository_lists=submit_lists,
            repository_owners=submit_owners,
        )
        if resp.status_code not in (httpx.codes.OK, httpx.codes.CREATED):
            logger.error(
                "Failed to submit variant analysis: %s %s",
                resp.status_code,
                resp.text,
            )
            return 1

        va_data = resp.json()
        variant_analysis_id = va_data["id"]
        logger.info("Submitted variant analysis ID: %d", variant_analysis_id)

        # 4. Poll for completion with timeout
        max_wait = getattr(args, "max_wait", 3600)
        start_time = _monotonic()

        while True:
            await asyncio.sleep(args.poll_interval)

            elapsed = _monotonic() - start_time
            if elapsed >= max_wait:
                logger.error(
                    "Polling timed out after %d seconds", int(elapsed)
                )
                return 1

            resp = await client.get_variant_analysis(
                controller_repo_id, variant_analysis_id
            )
            if resp.status_code != httpx.codes.OK:
                logger.error("Failed to poll variant analysis status")
                return 1

            status_data = resp.json()
            status = status_data["status"]
            logger.info("Variant analysis status: %s", status)

            if status == "succeeded":
                break
            elif status in ("failed", "cancelled"):
                logger.error("Variant analysis %s", status)
                return 1

        # 5. Download results
        output_dir = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        scanned_repos = status_data.get("scanned_repositories", [])
        logger.info("Downloading results for %d repositories", len(scanned_repos))

        for scanned_repo in scanned_repos:
            repo_id = scanned_repo["repository"]["id"]
            repo_name = scanned_repo["repository"]["full_name"]
            analysis_status = scanned_repo.get("analysis_status", "")

            if analysis_status != "succeeded":
                logger.warning(
                    "Skipping %s (status: %s)", repo_name, analysis_status
                )
                continue

            result_resp = await client.get_variant_analysis_repo_result(
                controller_repo_id, variant_analysis_id, repo_id
            )
            if result_resp.status_code != httpx.codes.OK:
                logger.warning("Could not get results for %s", repo_name)
                continue

            result_data = result_resp.json()
            artifact_url = result_data.get("artifact_url")
            if not artifact_url:
                logger.warning("No artifact URL for %s", repo_name)
                continue

            # Download SARIF artifact using unauthenticated client
            artifact_resp = await retry_download(artifact_url)
            if artifact_resp is None:
                logger.warning("Could not download artifact for %s", repo_name)
                continue

            # Save SARIF file
            safe_name = repo_name.replace("/", "-")
            sarif_path = output_dir / f"{safe_name}.sarif"
            sarif_path.write_bytes(artifact_resp.content)
            logger.info("Saved results for %s to %s", repo_name, sarif_path)

    logger.info("Cloud variant analysis complete. Results in %s", output_dir)
    return 0


async def retry_download(url):
    """Download an artifact from a URL with retries.

    Uses a separate unauthenticated client to avoid leaking tokens to
    external artifact hosts. Retries on transient server errors (5xx)
    and rate limiting (429) with exponential backoff.
    """
    async with httpx.AsyncClient() as download_client:
        for i in range(3):
            try:
                resp = await download_client.get(url, follow_redirects=True)
                if resp.status_code == httpx.codes.OK:
                    return resp
                if resp.status_code >= 500 or resp.status_code == 429:
                    logger.warning(
                        "Download attempt %d got status %d, retrying",
                        i + 1,
                        resp.status_code,
                    )
                    await asyncio.sleep(2 * (i + 1))
                    continue
                # Non-retryable error (4xx other than 429)
                logger.warning(
                    "Download failed with status %d", resp.status_code
                )
                return None
            except Exception as e:
                logger.warning("Download attempt %d failed: %s", i + 1, e)
                await asyncio.sleep(2 * (i + 1))
    return None
