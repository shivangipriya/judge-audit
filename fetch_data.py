"""Download the two public data files, pinned to one dataset revision (CC-BY-4.0, lmsys)."""
import hashlib, os, urllib.request
REV = "f7d2896d2cc5d80f8b55c2bbc722613555233c25"
BASE = f"https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/{REV}/data/"
FILES = {"human.parquet": "human-00000-of-00001-25f4910818759289.parquet",
         "gpt4_pair.parquet": "gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet"}
SHA256 = {"human.parquet": "4877bc46a40929f4082c3c79593700fb897b1d6c7f4c473032694a01322f5769", "gpt4_pair.parquet": "57068327ffb5f8fddb15fedbbfe40b26fe862da2326331e5cf64a42320a00e71"}
os.makedirs("data", exist_ok=True)
for local, remote in FILES.items():
    urllib.request.urlretrieve(BASE + remote, "data/" + local)
    digest = hashlib.sha256(open("data/" + local, "rb").read()).hexdigest()
    if digest != SHA256[local]:
        os.remove("data/" + local)
        raise SystemExit(f"{local}: checksum mismatch, file removed")
    print("saved and verified", local)
