"""A Hugging Face Hub in memory: the calls of `huggingface_hub` that create repositories, commit files and read them
replaced, so that a push runs offline and the test reads what it uploaded."""

from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from huggingface_hub import CommitOperationAdd, ModelCard, constants
from huggingface_hub.errors import RemoteEntryNotFoundError


class FakeHub:
    """Repositories as `{path: bytes}`, and each commit's repository and paths in order.

    A repository id without a namespace gets `user/`, as the Hub gives it the namespace of the token.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, downloads: Path) -> None:
        self.repos: dict[str, dict[str, bytes]] = {}
        self.commits: list[tuple[str, list[str]]] = []
        self._downloads = downloads
        monkeypatch.setattr('huggingface_hub.HfApi.create_repo', self._create_repo)
        monkeypatch.setattr('huggingface_hub.HfApi.create_branch', lambda *args, **kwargs: None)
        monkeypatch.setattr('huggingface_hub.HfApi.create_commit', self._create_commit)
        # upload_folder commits through this pipeline when hf_xet is installed, else through create_commit.
        monkeypatch.setattr('huggingface_hub._upload_pipeline.pipelined_upload', self._pipelined_upload)
        # The Hub checks the metadata of an uploaded README.md; parsing it here catches YAML it would refuse.
        monkeypatch.setattr('huggingface_hub.HfApi._validate_yaml', lambda api, content, **kwargs: ModelCard(content))
        monkeypatch.setattr('huggingface_hub.HfApi.file_exists', self._file_exists)
        monkeypatch.setattr('huggingface_hub.repocard.hf_hub_download', self._download)
        monkeypatch.setattr('huggingface_hub.HfApi.hf_hub_download', self._download)
        # Any other call to the Hub raises OfflineModeIsEnabled before it sends a request.
        monkeypatch.setattr(constants, 'HF_HUB_OFFLINE', True)

    def files(self, repo_id: str) -> list[str]:
        return sorted(self.repos[repo_id])

    def text(self, repo_id: str, path: str = 'README.md') -> str:
        return self.repos[repo_id][path].decode()

    def downloads_of(self, repo_id: str) -> Path:
        """Write the files of `repo_id` into a new directory, as a download of the repository would."""
        directory = self._downloads / 'snapshots' / f'{repo_id}-{len(self.commits)}'
        for path, data in self.repos[repo_id].items():
            (directory / path).parent.mkdir(parents=True, exist_ok=True)
            (directory / path).write_bytes(data)
        return directory

    def _create_repo(self, repo_id: str, **kwargs: Any) -> SimpleNamespace:
        repo_id = repo_id if '/' in repo_id else f'user/{repo_id}'
        self.repos.setdefault(repo_id, {})
        return SimpleNamespace(repo_id=repo_id)

    def _commit(self, repo_id: str, operations: Iterable[Any]) -> str:
        added = [op for op in operations if isinstance(op, CommitOperationAdd)]
        for op in added:
            with op.as_file() as file:
                self.repos[repo_id][op.path_in_repo] = file.read()
        self.commits.append((repo_id, sorted(op.path_in_repo for op in added)))
        return f'commit {len(self.commits)}'

    def _create_commit(self, repo_id: str, operations: Iterable[Any], **kwargs: Any) -> str:
        return self._commit(repo_id, operations)

    def _pipelined_upload(self, api: Any, *, repo_id: str, add_operations: Iterable[Any], **kwargs: Any) -> str:
        return self._commit(repo_id, add_operations)

    def _file_exists(self, repo_id: str, filename: str, **kwargs: Any) -> bool:
        return filename in self.repos.get(repo_id, {})

    def _download(self, repo_id: str, filename: str, **kwargs: Any) -> str:
        if not self._file_exists(repo_id, filename):
            url = f'https://huggingface.co/{repo_id}/resolve/main/{filename}'
            response = httpx2.Response(404, request=httpx2.Request('GET', url))
            raise RemoteEntryNotFoundError(f'{filename} is not in {repo_id}', response=response)
        path = self._downloads / repo_id / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.repos[repo_id][filename])
        return str(path)
