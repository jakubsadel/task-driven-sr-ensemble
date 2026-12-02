import shutil
import sys
import types
from pathlib import Path

import pytest
import torch

from task_driven_sr.training import wandb_epochs


class FakeArtifact:
    store: dict[str, list["FakeArtifact"]] = {}

    def __init__(self, name, type, metadata):
        self.name, self.type, self.metadata, self.files, self.aliases = name, type, metadata, {}, []
        self.deleted = False

    def add_file(self, path, name):
        self.files[name] = Path(path).read_bytes()

    def wait(self, timeout=None):
        return self

    @property
    def qualified_name(self):
        return f"task-driven-misr/xtreme-lpr/{self.name}:{self.version}"

    def download(self, root, skip_cache=False):
        for name, data in self.files.items():
            (Path(root) / name).write_bytes(data)

    def delete(self, delete_aliases=False):
        self.store[self.name].remove(self)
        self.deleted = True


class FakeRun:
    def __init__(self, run_id, folder=None):
        self.id, self.name, self.group, self.state = run_id, "rams-06_full", "restore-stage2", "finished"
        self.path = ["task-driven-misr", "xtreme-lpr", run_id]
        self.config = {"architecture": "rams", "study": {"seed": 42}, "training": {"epochs": 2}}
        self.folder = folder

    def log_artifact(self, artifact, aliases):
        versions = FakeArtifact.store.setdefault(artifact.name, [])
        for other in versions:  # aliases move to the newest version
            other.aliases = [a for a in other.aliases if a not in aliases]
        artifact.version, artifact.aliases = f"v{len(versions)}", list(aliases)
        versions.append(artifact)
        return artifact

    def files(self, per_page=None):
        return [types.SimpleNamespace(name=p.name, download=self._download(p)) for p in self.folder.iterdir()]

    @staticmethod
    def _download(path):
        def download(root, replace=True):
            shutil.copyfile(path, Path(root) / path.name)
            return open(Path(root) / path.name, "rb")
        return download

    def scan_history(self):
        return [{"epoch": 0}, {"epoch": 1}]


class FakeApi:
    def __init__(self, *args, **kwargs):
        pass

    def artifact(self, name, type=None):
        collection, alias = name.rsplit("/", 1)[1].split(":")
        for version in FakeArtifact.store.get(collection, []):
            if alias in version.aliases:
                return version
        raise ValueError(f"{name} not found")

    def artifacts(self, type, name, per_page=None):
        return list(FakeArtifact.store[name.rsplit("/", 1)[1]])

    def artifact_exists(self, name, type=None):
        try:
            self.artifact(name, type)
            return True
        except ValueError:
            return False

    def artifact_collection_exists(self, name, type=None):
        return name.rsplit("/", 1)[1] in FakeArtifact.store


@pytest.fixture
def fake_wandb(monkeypatch):
    FakeArtifact.store = {}
    module = types.SimpleNamespace(Artifact=FakeArtifact, Api=FakeApi)
    monkeypatch.setitem(sys.modules, "wandb", module)
    monkeypatch.setattr(wandb_epochs, "_API", FakeApi())
    return module


def _epoch(run_dir, epoch, value):
    trainable, frozen = {"head": torch.full((2,), float(value))}, {"pwc": torch.ones(3)}
    (run_dir / "epochs").mkdir(parents=True, exist_ok=True)
    torch.save(trainable, run_dir / "epochs" / f"{epoch:03d}.pth")
    torch.save(frozen, run_dir / "epochs" / "frozen.pth")
    torch.save({"epoch": epoch - 1, "runner_state": {}}, run_dir / "checkpoint_last.pth")
    torch.save({**trainable, **frozen}, run_dir / "rams_last.pth")


def test_epoch_uploads_restore_a_lost_run_and_archive_before_pruning(tmp_path, fake_wandb):
    pod = tmp_path / "pod"
    run = FakeRun("abc123", folder=pod)
    for epoch, best in ((1, True), (2, False)):
        _epoch(pod, epoch, epoch)
        wandb_epochs.upload_epoch(run, epoch, pod / "epochs" / f"{epoch:03d}.pth", pod / "checkpoint_last.pth",
                                  pod / "epochs" / "frozen.pth", best=best)
    assert wandb_epochs.restore("task-driven-misr/xtreme-lpr/new", tmp_path / "new", "rams", allow_missing=True) == {}
    with pytest.raises(FileNotFoundError):
        wandb_epochs.restore("task-driven-misr/xtreme-lpr/new", tmp_path / "new", "rams")
    # Each epoch's resume state belongs to that epoch; best points at epoch 1.
    resumed = tmp_path / "resumed"
    assert wandb_epochs.restore("task-driven-misr/xtreme-lpr/abc123", resumed, "rams") == {"last": 2, "best": 1}
    assert torch.equal(torch.load(resumed / "rams_last.pth")["head"], torch.full((2,), 2.0))
    assert torch.equal(torch.load(resumed / "rams_best.pth")["head"], torch.full((2,), 1.0))
    assert torch.load(resumed / "checkpoint_best.pth", weights_only=False)["epoch"] == 0
    # A chosen epoch starts a new run: its weights and resume state become the last ones.
    branch = tmp_path / "branch"
    assert wandb_epochs.restore("task-driven-misr/xtreme-lpr/abc123", branch, "rams", epoch=1) == {"last": 1}
    assert torch.equal(torch.load(branch / "rams_last.pth")["head"], torch.full((2,), 1.0))
    assert torch.load(branch / "checkpoint_last.pth", weights_only=False)["epoch"] == 0
    assert not (branch / "checkpoint_best.pth").exists()
    with pytest.raises(FileNotFoundError):
        wandb_epochs.restore("task-driven-misr/xtreme-lpr/abc123", branch, "rams", epoch=3)

    published = tmp_path / "published"
    published.mkdir()
    for name in ("rams_last.pth", "checkpoint_last.pth"):
        shutil.copyfile(pod / name, published / name)
    for name in ("rams_stable.pth", "checkpoint_stable.pth"):  # the state after the stable phase
        shutil.copyfile(pod / name.replace("stable", "last"), published / name)
    run.folder = published
    archive = wandb_epochs.archive(run, tmp_path / "D")
    assert archive == tmp_path / "D" / "restore-stage2" / "abc123__rams-06_full-seed42"
    assert (archive / "rams_stable.pth").is_file() and (archive / "checkpoint_stable.pth").is_file()
    assert sorted(p.name for p in (archive / "epochs").iterdir()) == ["001.pth", "002.pth", "frozen.pth"]
    assert wandb_epochs.prune(run, tmp_path / "D", apply=False) == 2
    assert len(FakeArtifact.store["restore-epochs-abc123"]) == 2

    (archive / "epochs" / "002.pth").write_bytes(b"damaged")
    with pytest.raises(OSError, match="Checksum mismatch"):
        wandb_epochs.prune(run, tmp_path / "D", apply=True)
    assert len(FakeArtifact.store["restore-epochs-abc123"]) == 2
    shutil.copyfile(pod / "epochs" / "002.pth", archive / "epochs" / "002.pth")
    assert wandb_epochs.prune(run, tmp_path / "D", apply=True) == 2
    assert FakeArtifact.store["restore-epochs-abc123"] == []


def test_archive_refuses_a_run_with_missing_epochs(tmp_path, fake_wandb):
    pod = tmp_path / "pod"
    run = FakeRun("gap", folder=pod)
    _epoch(pod, 1, 1)
    wandb_epochs.upload_epoch(run, 1, pod / "epochs" / "001.pth", None, pod / "epochs" / "frozen.pth", best=True)
    with pytest.raises(RuntimeError, match=r"lacks epoch uploads \[2\]"):
        wandb_epochs.archive(run, tmp_path / "D")


def test_archive_takes_a_branched_run_from_its_first_upload(tmp_path, fake_wandb):
    # A run started from epoch 1 of another run (train.sh RESTORE_INIT_FROM) uploads only epoch 2.
    pod = tmp_path / "pod"
    run = FakeRun("branch", folder=pod)
    _epoch(pod, 2, 2)
    wandb_epochs.upload_epoch(run, 2, pod / "epochs" / "002.pth", pod / "checkpoint_last.pth",
                              pod / "epochs" / "frozen.pth", best=True)
    with pytest.raises(RuntimeError, match=r"lacks epoch uploads \[1\]"):
        wandb_epochs.archive(run, tmp_path / "D")
    archive = wandb_epochs.archive(run, tmp_path / "D", first_epoch=2)
    assert sorted(p.name for p in (archive / "epochs").iterdir()) == ["002.pth", "frozen.pth"]


def test_archive_refuses_published_weights_that_differ_from_the_last_epoch(tmp_path, fake_wandb):
    pod = tmp_path / "pod"
    run = FakeRun("drift", folder=pod)
    for epoch in (1, 2):
        _epoch(pod, epoch, epoch)
        wandb_epochs.upload_epoch(run, epoch, pod / "epochs" / f"{epoch:03d}.pth", pod / "checkpoint_last.pth",
                                  pod / "epochs" / "frozen.pth", best=epoch == 1)
    published = tmp_path / "published"
    published.mkdir()
    shutil.copyfile(pod / "checkpoint_last.pth", published / "checkpoint_last.pth")
    torch.save({"head": torch.zeros(2), "pwc": torch.ones(3)}, published / "rams_last.pth")
    run.folder = published
    with pytest.raises(ValueError, match="published rams_last.pth differs from epoch 2"):
        wandb_epochs.archive(run, tmp_path / "D")
