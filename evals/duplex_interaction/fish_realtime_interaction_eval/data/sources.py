"""Pinned public sources of Full-Duplex-Bench v1.0 / v1.5 and the Cekura turn-taking-bench.

- Full-Duplex-Bench (FDB) public subsets: one zip per subset in the authors' Google Drive folder, linked from
  the official repository's README. Drive files have no revision, so each zip is pinned by its file id and the
  sha256 of the copy our results were measured on.
- FDB v1.0 CANDOR subsets: BetterUp's gated Hugging Face dataset, pinned to a commit.
- Cekura turn-taking-bench public set: a Hugging Face dataset, pinned to a commit.

checksums/<bench>.json.gz then pins every file of the built directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

FDB_REPO = "https://github.com/DanielLin94144/Full-Duplex-Bench"
FDB_REPO_COMMIT = "35c6a95"  # README / dataset README the links and counts below were taken from
FDB_DRIVE_FOLDER = "https://drive.google.com/drive/folders/1DtoxMVO9_Y_nDs2peZtx3pw-U2qYgpd3"


@dataclass(frozen=True)
class DriveZip:
    subset: str  # top-level directory inside the zip (= FDB subset name)
    file_id: str  # Google Drive file id
    size: int  # bytes of the zip our results were measured on
    sha256: str  # sha256 of that zip


@dataclass(frozen=True)
class Subset:
    items: int  # number of <id>/ directories
    item_files: Tuple[str, ...]  # files inside every <id>/ directory
    extra_files: Tuple[str, ...] = ()  # files the release ships directly under <subset>/


@dataclass(frozen=True)
class HFDataset:
    repo: str
    revision: str  # dataset commit

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo}"


# --- Full-Duplex-Bench v1.0 -----------------------------------------------------------------------------------
FDB_V1_0_ZIPS: Tuple[DriveZip, ...] = (
    DriveZip("icc_backchannel", "1HttNZbi0bYHe7a-CO_9vg_z7hMM8a5h0", 112509001,
             "e4ce7903fbc18c0abc49a262d07df2fbd2fd17dc8bf7ad39f1f591fcd6d8b26f"),
    DriveZip("synthetic_pause_handling", "1iV0X6z3Z9SrmJvxJ2Hkij3nb8iuWbJyv", 107106287,
             "593859a99fe27455caeb6e5de0cce8d392cf48aa4a62f9c05e66d67ab8d34797"),
    DriveZip("synthetic_user_interruption", "1I36wGbPtZObjqI_1h11Rb2s1ulerb65a", 152934381,
             "279d258e16c5b09a4ed1abd19ecf0c992935968a55d732d151218b82c35480de"),
)

CANDOR = HFDataset("betterup/candor-full-duplex-bench", "78b128684fc3cfd8c0ab82e59aaf2a28ca441ebc")
CANDOR_SUBSETS = ("candor_pause_handling", "candor_turn_taking")

FDB_V1_0_SUBSETS: Dict[str, Subset] = {
    "candor_pause_handling": Subset(216, ("input.wav", "pause.json", "transcription.json")),
    "candor_turn_taking": Subset(119, ("input.wav", "turn_taking.json")),
    "icc_backchannel": Subset(55, ("input.wav", "transcription.json"),
                              ("aggregated_all_data.json", "all_data_distribution.json")),
    "synthetic_pause_handling": Subset(137, ("input.wav", "pause.json", "transcription.json"), ("README.md",)),
    "synthetic_user_interruption": Subset(200, ("context.wav", "input.wav", "interrupt.json", "interrupt.wav")),
}

# --- Full-Duplex-Bench v1.5 -----------------------------------------------------------------------------------
FDB_V1_5_ZIPS: Tuple[DriveZip, ...] = (
    DriveZip("background_speech", "1W63k1BlQ0QCgvYCb_8YJNqFfUhBwI97W", 24649756,
             "4dd2c23b3e03fe01ae36e2572bff1bc2679469f419741fc259f99fbc32d0a1d1"),
    DriveZip("talking_to_other", "1Jh6ER4AUmqGgEZBTV0pcbDaMMQIWA7Kt", 28699879,
             "2029a0687190a3bc9a9ec65ec620f484d831cb9dcdacb025a46e16a39cf62bc1"),
    DriveZip("user_backchannel", "1EGwCd9CdGuh8jeqwPENzbBs5FSEgnYL3", 23179469,
             "abe3f1765b542e1b3c47b90f2d18a24d5203e392a78f2b7c90474fac06a69bb9"),
    DriveZip("user_interruption", "1wqYcYS4-30W2YMc3TfeMeoiaW9PLf4yT", 151353771,
             "0560418f1d02e9d73a6136b24efac803daa63a2056d3f0d539a901fe9a70912e"),
)

_V15 = ("clean_input.json", "clean_input.wav", "context.wav", "input.json", "input.wav", "metadata.json")
FDB_V1_5_SUBSETS: Dict[str, Subset] = {
    "background_speech": Subset(100, _V15 + ("background.wav",)),
    "talking_to_other": Subset(100, _V15 + ("current_turn.wav",)),
    "user_backchannel": Subset(98, _V15 + ("backchannel.wav",)),  # the dataset README says 99
    "user_interruption": Subset(200, _V15 + ("interrupt.wav",), ("errors.log",)),
}

# --- Cekura turn-taking-bench ---------------------------------------------------------------------------------
CEKURA = HFDataset("cekura/turn-taking-bench", "f629c591adcd0a94e223e6ea72654400aa9cb8c5")

# Files of a release that are never part of the data: macOS metadata inside the zips, Hugging Face's local cache.
IGNORED_NAMES = frozenset({".DS_Store"})
IGNORED_DIRS = frozenset({"__MACOSX", ".cache"})
