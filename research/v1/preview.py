"""Local V1.2 BERT-initialized PII detector and synthetic message evaluation."""

import argparse
import hashlib
import io
import json
import platform
import re
import sys
from pathlib import Path

import torch

from model import SEVEN_TYPES
from paper_model import PaperTagger

VERSION = "v1.2-bert-preview.1"
ASSETS = Path(__file__).resolve().parent / "preview"
SHA256 = {
    "model.pt": "45b79461bc71307a1b933b30ef9c38ff38586abaa983bbf273bb70e31761f081",
    "bert.pt": "48103ffd73b7f462b0e39cc5b11d2e4d0d01cd75c408624fbca8426e0e86d2b5",
    "daily.jsonl": "0a54a102a341ad58ef21491810513fc582205cd748c11343824196d854e3a75e",
    "notes.jsonl": "71eaabe5ad3f843cfb6bbf5f9feda20abb8f7fd15510b8c68fe60425cacd8f3c",
    "pressure.jsonl": "630225c8771285e72feb5ea83f38806e41b19f9c8b3419d55c0c9878f674a1a0",
}
# Digest of every predicted [start, end, type] in file order, from the original runs.
PREDICTIONS = {
    ("daily", "fixed"): "10f57329763a4f8aadf50edae4f4548dc3134725dd97ffea2a358db19770b282",
    ("daily", "extended"): "ca515a00b1b1e80e2e6b70a24e9f51443cd7373d6d6e3c0f6f639d4a39cafdb2",
    ("notes", "fixed"): "c069870c1f050dbe5318d16169f945e482bad563dd54c0f517e375a12d6f9988",
    ("notes", "extended"): "55fbdedc4def1c8763f680a74a56cc45834687a399e662233744aabf248b531f",
    ("pressure", "fixed"): "4137e632b0273e1da2bad54cf33987fce54f5f1aa89ad73340655232a800a96c",
    ("pressure", "extended"): "6bd6d3bbd324093632789f5bcd314c8cd6f4361e2ed91a5d66f1f111119ca27a",
}


def checked_bytes(name):
    if name == "pressure.jsonl":
        path = ASSETS.parent / "local" / name
        if not path.is_file():
            raise ValueError("缺少压力集。请先在 research/v1 运行 python prepare_pressure.py --download。")
    else:
        path = ASSETS / name
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError(f"{name} 校验失败，请重新获取 {VERSION}。")
    return data


def load_detector(extended=False):
    def checkpoint(name):
        return torch.load(io.BytesIO(checked_bytes(name)), weights_only=True, map_location="cpu")

    saved = checkpoint("model.pt")
    vocab, weights = saved["vocab"], saved["weights"]
    if extended:
        # Append only unseen characters. Training IDs (including PAD and UNK) never change.
        bank = checkpoint("bert.pt")
        unseen = [(c, i) for c, i in bank["lookup"].items() if c not in vocab]
        start = len(vocab) + 2
        vocab.update({c: j for j, (c, _) in enumerate(unseen, start)})
        extra = bank["bank"][[i for _, i in unseen]]
        weights["char_embedding.weight"] = torch.cat((weights["char_embedding.weight"], extra))
    model = PaperTagger(len(vocab) + 2, **saved["dimensions"], entity_types=SEVEN_TYPES)
    if saved["labels"] != model.labels or saved["architecture"] != model.architecture:
        raise ValueError("模型结构或标签与当前版本不一致。")
    model.load_state_dict(weights)
    return model.eval(), vocab


def mask(text, spans):
    parts, pos = [], 0
    for a, b, kind in spans:
        parts.extend((text[pos:a], f"[{kind}]"))
        pos = b
    return "".join(parts) + text[pos:]


def parse_case(line):
    """Parse independent tests. Require an explicit negative to catch missing markup."""
    prefix, body = line[:2], line[2:]
    if prefix not in ("+ ", "- ") or not body.strip():
        raise ValueError("请以 '+ ' 或 '- ' 开头，后面写一条消息。")
    spans, text, pos = [], "", 0
    for match in re.finditer(r"\{([A-Z_]+)\|([^{}|]+)\}", body):
        kind, value = match.groups()
        if kind not in SEVEN_TYPES or value.strip() != value:
            raise ValueError("标签不在七类中，或实体首尾有空格。")
        text += body[pos:match.start()]
        spans.append((len(text), len(text) + len(value), kind))
        text += value
        pos = match.end()
    text += body[pos:]
    if "{" in text or "}" in text or bool(spans) != (prefix == "+ "):
        raise ValueError("请检查 {类型|实体} 标记，正例必须有标记，负例不能有标记。")
    return text, spans


def custom_cases(path):
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip() or line.startswith("#"):
                continue
            try:
                text, spans = parse_case(line.rstrip("\r\n"))
                if text in seen:
                    raise ValueError("同一条消息重复出现。")
                seen.add(text)
            except ValueError as exc:
                raise ValueError(f"第 {number} 行：{exc}") from exc
            rows.append(dict(text=text, spans=spans, line=number))
    if not rows:
        raise ValueError("没有可评测的消息。")
    return rows


def ratio(n, d):
    return n / d if d else None


def score(gold, predicted):
    """Message coverage ignores type and overmasking. Strict micro F1 counts exact spans."""
    positive = covered = flagged = exact = extra = tp = fp = fn = 0
    types = {k: dict(total=0, covered=0, exact=0) for k in SEVEN_TYPES}
    for truth, guess in zip(gold, predicted, strict=True):
        expected, found = set(map(tuple, truth)), set(map(tuple, guess))
        target = {i for a, b, _ in expected for i in range(a, b)}
        masked = {i for a, b, _ in found for i in range(a, b)}
        if expected:
            positive += 1
            covered += target <= masked
            exact += expected == found
        else:
            flagged += bool(found)
        extra += len(masked - target)
        tp += len(expected & found)
        fp += len(found - expected)
        fn += len(expected - found)
        for a, b, kind in expected:
            types[kind]["total"] += 1
            types[kind]["covered"] += masked.issuperset(range(a, b))
            types[kind]["exact"] += (a, b, kind) in found
    negative = len(gold) - positive
    return dict(positive=positive, covered=covered, coverage=ratio(covered, positive),
                negative=negative, flagged=flagged, false_positive_rate=ratio(flagged, negative),
                exact=exact, extra_chars=extra, tp=tp, fp=fp, fn=fn,
                f1=ratio(2 * tp, 2 * tp + fp + fn), by_type=types)


def evaluate(model, vocab, rows):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    predictions = [None] * len(rows)
    for offset in range(0, len(rows), 32):
        ids = order[offset:offset + 32]
        batch = model.predict([rows[i]["text"] for i in ids], vocab)
        for index, spans in zip(ids, batch, strict=True):
            predictions[index] = spans
        done = offset + len(ids)
        if len(rows) >= 512 and (done % 1024 == 0 or done == len(rows)):
            print(f"已评测 {done}/{len(rows)}", file=sys.stderr, flush=True)
    return predictions


def report_for(rows, predictions, dataset, mode):
    gold = [r["spans"] for r in rows]
    result = dict(version=VERSION, mode=mode, dataset=dataset, count=len(rows),
                  system=platform.system(), machine=platform.machine(),
                  python=platform.python_version(), torch=str(torch.__version__),
                  model_sha256=SHA256["model.pt"], overall=score(gold, predictions))
    if mode == "extended":
        result["lookup_sha256"] = SHA256["bert.pt"]
    if dataset == "custom":
        # Only the tester sees the line numbers. Do not put user text or paths in reports.
        for row, spans in zip(rows, predictions, strict=True):
            if row["spans"] != spans:
                print(f"第 {row['line']} 行不完全匹配　预期 {row['spans']}　预测 {spans}")
        return result
    packed = json.dumps(predictions, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(packed).hexdigest()
    result.update(data_sha256=SHA256[dataset + ".jsonl"], predictions_sha256=digest,
                  matches_reference=digest == PREDICTIONS[dataset, mode])
    for field in ("lang", "source"):
        groups = {}
        for key in sorted({row[field] for row in rows}):
            indices = [i for i, row in enumerate(rows) if row[field] == key]
            groups[key] = score([gold[i] for i in indices], [predictions[i] for i in indices])
        result["by_" + field] = groups
    return result


def percent(value):
    return "N/A" if value is None else f"{value:.2%}"


def show(label, s):
    print(f"{label}  完整覆盖 {s['covered']}/{s['positive']} ({percent(s['coverage'])})"
          f"  负例误报 {s['flagged']}/{s['negative']} ({percent(s['false_positive_rate'])})"
          f"  严格实体 F1 {percent(s['f1'])}")


def interactive(model, vocab):
    print("仅输入虚构消息。输出可能漏遮，请勿转发。输入 /quit 或按 Ctrl+C 退出。")
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            return
        if text == "/quit":
            return
        if text.strip():
            spans = model.predict([text], vocab)[0]
            print(mask(text, spans))
            print("区间", spans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--check", dest="dataset", action="store_const", const="notes",
                      help="复核 90 条手写合成消息")
    task.add_argument("--daily", dest="dataset", action="store_const", const="daily",
                      help="评测 5,000 条日常合成消息")
    task.add_argument("--pressure", dest="dataset", action="store_const", const="pressure",
                      help="评测 4,119 条跨来源压力消息，需先运行 prepare_pressure.py")
    task.add_argument("--evaluate", type=Path, metavar="FILE", help="评测自己标注的 UTF-8 合成消息")
    parser.add_argument("--extended", action="store_true", help="启用未见字符补查")
    parser.add_argument("--report", type=Path, help="新建汇总 JSON，不保存消息原文")
    args = parser.parse_args()
    dataset = "custom" if args.evaluate else args.dataset
    if args.report and not dataset:
        parser.error("--report 需要指定评测任务。")
    if args.report and args.report.exists():
        parser.error("报告已存在，请换一个文件名。")
    mode = "extended" if args.extended else "fixed"
    print(f"{VERSION}  {mode}  CPU  Python {platform.python_version()}  PyTorch {torch.__version__}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, vocab = load_detector(args.extended)
    if dataset is None:
        return interactive(model, vocab)
    if args.evaluate:
        rows = custom_cases(args.evaluate)
    else:
        rows = [json.loads(line) for line in checked_bytes(dataset + ".jsonl").splitlines()]
    result = report_for(rows, evaluate(model, vocab, rows), dataset, mode)
    show(f"{dataset} ({len(rows)})", result["overall"])
    for lang, stats in result.get("by_lang", {}).items():
        show(lang, stats)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(f"汇总已保存到 {args.report}")
    if "matches_reference" in result:
        if not result["matches_reference"]:
            print("DIFF  逐条预测与参考结果不同，请记录系统和依赖版本。", file=sys.stderr)
            return 1
        print("PASS  逐条预测与参考结果一致。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit(f"评测未完成：{exc}")
