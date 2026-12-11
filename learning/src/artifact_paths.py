"""在用户清理旧权重后，只为历史复现显式解析归档位置；新模型训练初始化不得使用本模块。"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "learning/reports/fresh-restart-20261211/cleanup.json"


def historical_weight(path, *, catalog=CATALOG):
    """返回原文件或校验通过的归档文件；只读解析，不复制回工作区，也不初始化模型。"""
    requested = Path(path)
    if requested.is_file():
        return requested
    records = json.loads(Path(catalog).read_text())
    matches = [record for record in records["weights"] if record["original_path"] == str(requested)]
    if len(matches) != 1 or matches[0]["status"] != "archived_verified":
        raise FileNotFoundError(f"旧权重没有可核对的归档记录：{requested}")
    record = matches[0]
    archived = Path(record["archive_path"]).resolve()
    if not archived.is_relative_to(Path(records["archive_root"]).resolve()) or not archived.is_file():
        raise FileNotFoundError(f"归档路径无效：{archived}")
    with archived.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != record["sha256"]:
        raise ValueError(f"归档权重摘要不符：{archived}")
    return archived
