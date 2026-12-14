"""Pinned public sources of the six benchmarks.

Every download is pinned to an immutable revision (a Hugging Face dataset commit or a GitHub commit) and,
where the host publishes it, to the file's sha256. A file that does not match is rejected before anything
is built from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class HFFile:
    repo: str  # Hugging Face dataset repository
    revision: str  # dataset commit
    path: str  # file inside the repository
    sha256: Optional[str] = None  # None: small non-LFS file, pinned by the commit only


MMAU_PARQUET = HFFile(
    "gamma-lab-umd/MMAU-test-mini", "ccd9696c0111ea7060827598f310558df0b71b0a", "test_mini.parquet",
    "54b76f440db843546f9ad49a1518cc22371f63a266f034ba6bd4343b7b6fde86",
)

MMAR_META = HFFile(
    "BoJack/MMAR", "3bd051123480e80d273ae9e8e9f1653f49010ac7", "MMAR-meta.json",
    "7240ecca11b252c782ef44d4d19f711dd9b8424656a2bc3f92c548e318d25cee",
)
MMAR_AUDIO = HFFile(
    "BoJack/MMAR", "3bd051123480e80d273ae9e8e9f1653f49010ac7", "mmar-audio.tar.gz",
    "a84cea951de2e4ef9fbf23a003a7f6a4e319df7d62bf3a36c4f09efc56612c12",
)

_MMSU = ("ddwang2000/MMSU", "548e2283105825bf908a7db5c09c00dbcf42bd4c")
MMSU_PARQUETS: Tuple[HFFile, ...] = (
    HFFile(*_MMSU, "data/train-00000-of-00003.parquet", "af33755e6dbc2bfa22d37186964c91f579dd1f2419680fc56a090368f6c70eb9"),
    HFFile(*_MMSU, "data/train-00001-of-00003.parquet", "aa9de4cdef5e2da81078d016dfdc024e594fe42e70a53050ae792de198bfa666"),
    HFFile(*_MMSU, "data/train-00002-of-00003.parquet", "392e1c1a57d3a1ba732d617e97452b48214541cd257d59005d92ccccc9e7b020"),
)

AUDIOMC_PARQUET = HFFile(
    "ScaleAI/audiomc", "90ea11040fd05f41cf433b90f97ada45d847c500", "data/test-00000-of-00001.parquet",
    "7661987d2896fdb47d41948a10e0f0489afa5ceb2a766414c9bb3ab0a76ecb2e",
)

BBA_REPO = ("ArtificialAnalysis/big_bench_audio", "af7bb9c25b015792583ca4da3ee27ec62cb79fe6")
BBA_META = HFFile(*BBA_REPO, "metadata.jsonl", "102a7de908f466f6c415042033e11dc8cfcd73e4687d3a00d0fe5b25b0517657")
# The spoken questions are BIG-Bench Hard questions read verbatim; the judge needs their text, which the
# Big Bench Audio release does not carry. It comes from the official BIG-Bench Hard repository.
BBH_COMMIT = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
BBH_URL = "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/{commit}/bbh/{task}.json"
BBH_SHA256: Dict[str, str] = {
    "formal_fallacies": "4c1adb664821157faade1d4153685403afcc02648f3c180a608a18f17f589629",
    "navigate": "b7944dfd3c81da5c4815bd75b00d6fa3c64140823498e78ed496f4c3d36f7f0d",
    "object_counting": "8acef14dbbdd40d2326ef7755750b6b5fe919fef06276af1bab3f1c297f022ff",
    "web_of_lies": "3e60323f8514a107fdb4edf35f8832a9171c5a09c0eaa47823559de905e8ab8b",
}

_MMAU_PRO = ("gamma-lab-umd/MMAU-Pro", "b8516c217464d53be36d6dc334fda3cd578ed103")
MMAU_PRO_PARQUET = HFFile(*_MMAU_PRO, "test.parquet", "6a0d3d5ded7ea0ced0aa73365a75804a9eeec19db00216890b2349975d097c97")
MMAU_PRO_ZIP = HFFile(*_MMAU_PRO, "data.zip", "8fab3e820b27bf7f239ae74a45a1085f1364b6971a7b5ac53f220d091b9b111c")
