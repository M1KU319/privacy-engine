"""Rebuild the V1.2 pressure set from four pinned test files and 96 synthetic pilot rows."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request


HERE = Path(__file__).resolve().parent
LOCAL = HERE / "local"
PREVIEW = HERE / "preview"
PRESSURE_SHA256 = "630225c8771285e72feb5ea83f38806e41b19f9c8b3419d55c0c9878f674a1a0"
FILES = {
    "rule": "cheez-test_rule_zh.jsonl",
    "llm": "cheez-test_llm.jsonl",
    "chat": "chat-pii_bench_zh_chat.jsonl",
    "hard": "hard-test.jsonl",
}
LABELS = {
    "GIVENNAME": "PER", "SURNAME": "PER", "PERSON": "PER", "CITY": "LOC",
    "EMAIL": "EMAIL", "TELEPHONENUM": "PHONE", "PHONE": "PHONE",
}
CHEEZ = dict(LABELS, IDCARDNUM="ID_CARD", PASSPORTNUM="PASSPORT", CREDITCARDNUMBER="CREDIT_CARD")
CHAT = dict(LABELS, ID_NUMBER="ID_CARD", PASSPORT="PASSPORT")


def source_lines(path, spec, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path.name}. Use --download or --raw DIR.")
        url = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}".format(**spec)
        print("Downloading", path.name, flush=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(f"Download checksum mismatch for {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return data.splitlines()


def project(source, row):
    text = row["text"]
    if source in ("rule", "llm"):
        lang, mapping = row["lang"], CHEEZ
        tags = sorted(row["spans"])
    else:
        lang, mapping = ("zh", CHAT) if source == "chat" else ("en", LABELS)
        tags = sorted((e["start"], e["end"], (e.get("type") or e["label"]).upper())
                      for e in row["entities"])
    # A given name next to a surname is a single PER, including horizontal whitespace.
    spans = []
    i = 0
    while i < len(tags):
        a, b, kind = tags[i]
        i += 1
        if i < len(tags):
            x, y, other = tags[i]
            if {kind, other} == {"GIVENNAME", "SURNAME"} and re.fullmatch(r"[ \t\u3000]*", text[b:x]):
                b = y
                i += 1
        if kind in mapping:
            spans.append((a, b, mapping[kind]))
    return dict(lang=lang, source=source, text=text, spans=spans)


def build(raw, download=False):
    sources = json.loads((HERE / "sources.json").read_bytes())
    indices = json.loads((PREVIEW / "pressure_index.json").read_bytes())
    rows = [json.loads(line) for line in (PREVIEW / "pilot.jsonl").read_bytes().splitlines()]
    for source, name in FILES.items():
        lines = source_lines(raw / name, sources[name], download)
        rows.extend(project(source, json.loads(lines[i])) for i in indices[source])
    data = b"".join((json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
                    for row in rows)
    if hashlib.sha256(data).hexdigest() != PRESSURE_SHA256:
        raise ValueError("Pressure set does not match the frozen V1.2 split.")
    LOCAL.mkdir(parents=True, exist_ok=True)
    dest = LOCAL / "pressure.jsonl"
    if not dest.exists():
        with dest.open("xb") as stream:
            stream.write(data)
    elif dest.read_bytes() != data:
        raise FileExistsError("Different local/pressure.jsonl exists. Move it before rebuilding.")
    print(f"OK  local/pressure.jsonl  {len(rows)} rows  SHA-256 {PRESSURE_SHA256}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=LOCAL / "raw", help="folder of original JSONL files")
    parser.add_argument("--download", action="store_true", help="download missing files from Hugging Face")
    args = parser.parse_args()
    try:
        build(args.raw, args.download)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
