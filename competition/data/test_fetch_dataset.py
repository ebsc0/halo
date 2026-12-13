"""CPU tests of `fetch_dataset.lay_out` on a stub of the dataset repository, laid out as `stage_dataset.py` builds it,
with an image that both rounds name in a round-1 tar only. Nothing is downloaded.
`pytest competition/data/test_fetch_dataset.py`"""

import io
import json
import shutil
import tarfile
from pathlib import Path

import fetch_dataset
import pytest
from stage_dataset import INDEX, ROOT

ROUND1_ONLY, SHARED, ROUND1_OTHER = "trainset/v1/views/a.png", "trainset/v1/views/s.png", "trainset/v1/views/b.png"
ROUND2_ONLY, RL = "trainset/v2/views/c.png", "rl/r1/views/g.png"
SHARDS = {
    "views/round1-000.tar": [ROUND1_ONLY, SHARED],
    "views/round1-001.tar": [ROUND1_OTHER],
    "views/round2-000.tar": [ROUND2_ONLY],
    "views/rl-000.tar": [RL],
}


def row(*paths):
    """A row or group whose prompt names `paths`, each as an image part under the mount."""
    images = [{"type": "image", "image": f"{ROOT}{path}"} for path in paths]
    return {"id": "x", "prompt": [{"role": "user", "content": [*images, {"type": "text", "text": "Task: close"}]}]}


class StubRepo:
    """The repository's files under `root`. `fetch` stands in for `hf_hub_download` and records each name."""

    def __init__(self, root: Path):
        self.root, self.fetched = root, []

    def write(self, name, data: bytes):
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_bytes(data)

    def write_jsonl(self, name, lines):
        self.write(name, "".join(json.dumps(line) + "\n" for line in lines).encode())

    def write_tar(self, name, paths):
        """A tar as `stage_dataset.build_shard` writes it: members named by their path under the mount."""
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for path in paths:
                info = tarfile.TarInfo(path)
                info.size = len(path.encode())
                tar.addfile(info, io.BytesIO(path.encode()))
        self.write(name, buffer.getvalue())

    def fetch(self, name, folder=None):
        self.fetched.append(name)
        if folder is None:
            return self.root / name
        dest = Path(folder) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.root / name, dest)
        return dest

    def tars_fetched(self):
        return sorted(name for name in self.fetched if name.endswith(".tar"))


@pytest.fixture
def repo(tmp_path):
    stub = StubRepo(tmp_path / "repo")
    stub.write_jsonl("rows/rows_round1.jsonl", [row(ROUND1_ONLY), row(SHARED, SHARED), row(ROUND1_OTHER)])
    stub.write_jsonl("rows/rows_round2.jsonl", [row(SHARED), row(ROUND2_ONLY)])
    stub.write_jsonl("rl/groups.jsonl", [row(RL)])
    stub.write_jsonl("rl/groups_like.jsonl", [row(RL)])
    stub.write_jsonl("episodes/v2/episodes_train.jsonl", [{"id": "train-1"}])
    stub.write_jsonl("episodes/v2/episodes_dev.jsonl", [{"id": "dev-1"}])
    for name, paths in SHARDS.items():
        stub.write_tar(name, paths)
    stub.write_jsonl(INDEX, [{"path": path, "shard": name} for name, paths in SHARDS.items() for path in paths])
    return stub


def unpacked(to: Path):
    return sorted(str(path.relative_to(to)) for path in to.rglob("*.png"))


def test_round2_unpacks_its_image_from_a_round1_tar(repo, tmp_path):
    to = tmp_path / "halo"
    fetch_dataset.lay_out(repo.fetch, to, "round2")
    assert unpacked(to) == sorted([SHARED, ROUND2_ONLY])
    assert (to / SHARED).read_bytes() == SHARED.encode()
    assert repo.tars_fetched() == ["views/round1-000.tar", "views/round2-000.tar"]
    assert not list(to.rglob("*.tar"))


def test_everything_unpacks_every_tar_and_names_images_under_to(repo, tmp_path):
    to = tmp_path / "halo"
    fetch_dataset.lay_out(repo.fetch, to)
    assert unpacked(to) == sorted(path for paths in SHARDS.values() for path in paths)
    assert repo.tars_fetched() == sorted(SHARDS)
    rows = (to / "rows/s2/rows_s2.jsonl").read_text()
    assert ROOT not in rows and f'"{to}/{ROUND2_ONLY}"' in rows
    assert (to / "rl/r1/merged/groups_like.jsonl").is_file() and (to / "trainset/v2/episodes_dev.jsonl").is_file()


def test_rerun_reads_no_tar(repo, tmp_path):
    to = tmp_path / "halo"
    fetch_dataset.lay_out(repo.fetch, to, "round2")
    repo.fetched.clear()
    fetch_dataset.lay_out(repo.fetch, to, "round2")
    assert repo.tars_fetched() == []


def test_image_missing_from_the_index_stops_before_any_tar(repo, tmp_path):
    repo.write_jsonl(
        INDEX, [{"path": path, "shard": name} for name, paths in SHARDS.items() for path in paths if path != SHARED]
    )
    with pytest.raises(SystemExit, match=f"1 images .* are not in {INDEX}, such as {SHARED}"):
        fetch_dataset.lay_out(repo.fetch, tmp_path / "halo", "round2")
    assert repo.tars_fetched() == []


def test_image_missing_from_its_tar_stops(repo, tmp_path):
    repo.write_tar("views/round1-000.tar", [ROUND1_ONLY])
    with pytest.raises(SystemExit, match=f"views/round1-000.tar: 1 images .* such as {SHARED}"):
        fetch_dataset.lay_out(repo.fetch, tmp_path / "halo", "round2")
