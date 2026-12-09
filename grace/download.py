"""Automatic dataset download (Data availability statement of the paper).

Datasets that are freely downloadable are fetched automatically:
  * ASSIST2009 skill-builder 2009-2010 (corrected file, official Google Drive link of the data provider)
  * EdNet-KT1 + EdNet Contents (official bit.ly links of riiid/ednet)
  * XES3G5M (official Google Drive link of ai4ed/XES3G5M)

Two datasets cannot be fetched without an account (stated in the paper itself):
  * Junyi (PSLC DataShop dataset 1198, free account required)
  * ASSIST2017 (competition site, free sign-up returns a link by e-mail)
For these the script checks the expected files and prints exact instructions.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import tarfile
import time
import zipfile

SOURCES = {
    "assist2009": {
        # the paper deduplicates repeated interactions -> ORIGINAL release (skill_builder_data.csv, with duplicates).
        # Its legacy Drive link is no longer script-downloadable; the official file is fetched from Hugging Face and verified
        # by SHA-256 (525,534 rows). Fallback: the provider's corrected file.
        "files_any": ["skill_builder_data.csv", "skill_builder_data_corrected.csv"],
        "files": ["skill_builder_data.csv"],
        "hf_files": [
            ("skill_builder_data.csv", "https://huggingface.co/datasets/Abdelrahman234013/skill_builder_data/resolve/main/skill_builder_data.csv",
             "f22e3fb7872c1784ce93b0f9ebabbe0cbcac4f896fd8b4a11667b9715d77dbdc"),
            ("skill_builder_data.csv", "https://huggingface.co/datasets/Lucy9999/assist2009/resolve/main/skill_builder_data.csv",
             "f22e3fb7872c1784ce93b0f9ebabbe0cbcac4f896fd8b4a11667b9715d77dbdc"),
        ],
        "gdrive": ["https://drive.google.com/file/d/1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE/view?usp=sharing"],
        "page": "https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010",
    },
    "ednet": {
        "files": ["KT1", "contents/questions.csv"],
        "urls": {"KT1.zip": "http://bit.ly/ednet_kt1", "contents.zip": "http://bit.ly/ednet-content"},
        "page": "https://github.com/riiid/ednet",
    },
    "xes3g5m": {
        "files": ["XES3G5M"],
        "gdrive": ["https://drive.google.com/file/d/1eFiIYyh5O2V90RA0brammGH6EpHvPDQe/view"],
        "page": "https://github.com/ai4ed/XES3G5M",
    },
    "junyi": {
        "files": ["junyi_ProblemLog_original.csv", "junyi_Exercise_table.csv"],
        "manual": (
            "Junyi (PSLC DataShop dataset 1198) needs a free DataShop account.\n"
            "  1. Open https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198 and log in.\n"
            "  2. On the 'Files' tab download the Junyi archive.\n"
            "  3. Put the downloaded archive (zip/tar/gz, no need to extract) or the two CSV files\n"
            "     junyi_ProblemLog_original.csv and junyi_Exercise_table.csv into  {dir}\n"
            "     (alternatively set env GRACE_JUNYI_URL to a direct URL of the zip you are allowed to use, or run with\n"
            "     --allow_hf / GRACE_ALLOW_HF=1 to fetch the official original files from Hugging Face (SHA-256 verified;\n"
            "     non-commercial use only, cite Chang, Hsu & Chen, EDM 2015)."
        ),
        "env_url": "GRACE_JUNYI_URL",
        # official 2015 release files on Hugging Face (Chang, Hsu & Chen, EDM 2015; non-commercial use, cite the
        # paper); SHA256 of the official files. Used only with --allow_hf / GRACE_ALLOW_HF=1.
        "optin_hf_files": [
            ("junyi_Exercise_table.csv",
             "https://huggingface.co/datasets/Lucy9999/junyi2015/resolve/main/junyi_Exercise_table.csv",
             "13292cc2c809985abbacedaba434e39aeb02a7fcb2a32f17b60c4d3f4d769546"),
            ("junyi_ProblemLog_original.csv",
             "https://huggingface.co/datasets/Lucy9999/junyi2015/resolve/main/junyi_ProblemLog_original.csv",
             "a7c99ede1f9b19648fdcd953b6ca0b0282bd31f2f913bd9d26b23aa9fcb36a25"),
        ],
    },
    "assist2017": {
        "files": ["anonymized_full_release_competition_dataset.csv"],
        "manual": (
            "ASSIST2017 needs a free sign-up on https://sites.google.com/view/assistmentsdatamining/dataset\n"
            "  (a download link is sent by e-mail). Put\n"
            "  anonymized_full_release_competition_dataset.csv  into  {dir}\n"
            "  (alternatively set env GRACE_ASSIST2017_URL to the direct link you received, or run with --allow_hf\n"
            "   to fetch the official original file from Hugging Face, verified by SHA-256 — only if the dataset's terms allow it for you)."
        ),
        "env_url": "GRACE_ASSIST2017_URL",
        # opt-in (the provider asks for a sign-up): GRACE_ALLOW_HF=1 or `run_all.py --allow_hf`
        "optin_hf_files": [
            ("anonymized_full_release_competition_dataset.csv",
             "https://huggingface.co/datasets/Lucy9999/assist2017/resolve/main/Released%20Full%20Dataset/anonymized_full_release_competition_dataset.csv",
             "b5b366b11d9250af319f3117c5ccb39544fd72379026bfd33514e4bbd047bf73"),
        ],
    },
}


def raw_dir(data_root: str, name: str) -> str:
    d = os.path.join(data_root, "raw", name)
    os.makedirs(d, exist_ok=True)
    return d


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_verified(d: str, entries) -> bool:
    """Download (name, url, sha256) entries; entries with the same name are alternative URLs of one file.
    Every distinct file must be obtained; a file is kept only if its SHA-256 matches."""
    names = list(dict.fromkeys(e[0] for e in entries))
    for name in names:
        out = os.path.join(d, name)
        got = False
        for _, url, digest in [e for e in entries if e[0] == name]:
            if os.path.exists(out) and _sha256(out) == digest:
                got = True
                break
            print(f"  [download] {name} <- {url}")
            if _http(url, out + ".part"):
                if _sha256(out + ".part") == digest:
                    os.replace(out + ".part", out)
                    print(f"  [download] SHA-256 verified ({digest[:12]}...)")
                    got = True
                    break
                print("  [download] checksum mismatch; file discarded")
                os.remove(out + ".part")
            # an incomplete .part is kept: the next run resumes it
        if not got:
            return False
    return True


def hf_allowed() -> bool:
    return os.environ.get("GRACE_ALLOW_HF", "0").lower() in ("1", "true", "yes")


def _unpack_all(d: str, wanted) -> None:
    """Extract every archive dropped into d (zip / tar / tar.gz / .gz) and move the wanted files to d."""
    import gzip
    for arc in glob.glob(os.path.join(d, "**", "*"), recursive=True):
        if not os.path.isfile(arc) or arc.endswith((".csv", ".part")):
            continue
        try:
            if zipfile.is_zipfile(arc) or tarfile.is_tarfile(arc):
                _extract(arc, os.path.join(d, "_extracted"))
            elif arc.endswith(".gz"):
                with gzip.open(arc, "rb") as fi, open(arc[:-3], "wb") as fo:
                    shutil.copyfileobj(fi, fo)
        except Exception as e:
            print(f"  [download] could not unpack {arc}: {e}")
    for f in wanted:
        if not os.path.exists(os.path.join(d, f)):
            hits = [h for h in glob.glob(os.path.join(d, "**", os.path.basename(f)), recursive=True) if "__MACOSX" not in h]
            if hits:
                shutil.move(hits[0], os.path.join(d, f))


def _have(d: str, files) -> bool:
    return all(os.path.exists(os.path.join(d, f)) for f in files)


def _extract(path: str, dest: str) -> None:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            z.extractall(dest)
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as t:
            t.extractall(dest)


def _drive_id(url: str):
    import re
    for pat in (r"/file/d/([A-Za-z0-9_-]{10,})", r"[?&]id=([A-Za-z0-9_-]{10,})", r"/folders/([A-Za-z0-9_-]{10,})"):
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def _gdown(url: str, out: str, retries: int = 3) -> bool:
    """Google-Drive download that works with gdown 4.x, 5.x and 6.x (by file id; no 'fuzzy' argument)."""
    try:
        import gdown  # noqa
    except ImportError:
        print("  [download] installing gdown ...")
        os.system(f"{sys.executable} -m pip install -q 'gdown>=5.1'")
    import gdown
    fid = _drive_id(url)
    for attempt in range(1, retries + 1):
        try:
            r = gdown.download(id=fid, output=out, quiet=False) if fid else gdown.download(url=url, output=out, quiet=False)
            if r is not None and os.path.exists(out) and os.path.getsize(out) > 0:
                return True
        except Exception as e:  # pragma: no cover - network
            print(f"  [download] gdown attempt {attempt}/{retries} failed: {e}")
        time.sleep(5 * attempt)
    return False


def _http(url: str, out: str, retries: int = 5) -> bool:
    """Streamed download with retries; an interrupted transfer resumes with an HTTP Range request."""
    import time
    import requests
    for attempt in range(1, retries + 1):
        try:
            have = os.path.getsize(out) if os.path.exists(out) else 0
            hdr = {"Accept-Encoding": "identity"}          # byte offsets must match the server's
            if have:
                hdr["Range"] = f"bytes={have}-"
            with requests.get(url, stream=True, timeout=60, allow_redirects=True, headers=hdr) as r:
                if r.status_code == 416:          # range beyond the end: restart cleanly
                    os.remove(out)
                    raise IOError("416 Range Not Satisfiable; restarting the download")
                if r.status_code == 206 and not r.headers.get("Content-Range", "").startswith(f"bytes {have}-"):
                    os.remove(out)
                    raise IOError("unexpected Content-Range; restarting the download")
                r.raise_for_status()
                final = r.url
                if "drive.google.com" in final or "docs.google.com" in final:
                    return _gdown(final, out)
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(out, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            return os.path.getsize(out) > 0
        except Exception as e:  # pragma: no cover - network
            print(f"  [download] http attempt {attempt}/{retries} failed for {url}: {e}")
            time.sleep(min(60, 5 * attempt))
    return False


def _resolve(url: str) -> str:
    import requests
    try:
        r = requests.head(url, allow_redirects=True, timeout=30)
        return r.url
    except Exception:
        return url


def download(name: str, data_root: str) -> bool:
    src = SOURCES[name]
    d = raw_dir(data_root, name)
    if name in ("junyi", "assist2017", "assist2009"):
        _unpack_all(d, src.get("files_any", src["files"]))   # archives you dropped in are unpacked automatically
    if "files_any" in src and any(os.path.exists(os.path.join(d, f)) for f in src["files_any"]) and \
            os.path.exists(os.path.join(d, src["files"][0])):
        print(f"[download] {name}: already present in {d}")
        return True
    if _have(d, src["files"]):
        print(f"[download] {name}: already present in {d}")
        return True
    print(f"[download] {name} -> {d}")

    if name == "assist2009":
        if _fetch_verified(d, src["hf_files"]):
            return True
        if os.path.exists(os.path.join(d, "skill_builder_data_corrected.csv")):
            return True
        print("  original release not reachable; using the provider's corrected file (Table-1 statistics will differ)")
        out = os.path.join(d, "skill_builder_data_corrected.csv")
        ok = _gdown(src["gdrive"][0], out + ".tmp")
        if ok:
            tmp = out + ".tmp"
            if zipfile.is_zipfile(tmp):
                _extract(tmp, d)
                os.remove(tmp)
                cands = glob.glob(os.path.join(d, "**", "*.csv"), recursive=True)
                cands = [c for c in cands if "skill_builder" in os.path.basename(c)]
                if cands:
                    shutil.move(cands[0], out)
            else:
                shutil.move(tmp, out)
        if not ok:
            print(f"  could not download; get skill_builder_data_corrected.csv manually from {src['page']} into {d}")
        return ok and os.path.exists(out)

    if name == "ednet":
        for fname, url in src["urls"].items():
            out = os.path.join(d, fname)
            if not os.path.exists(out):
                final = _resolve(url)
                ok = _gdown(final, out) if "google" in final else _http(final, out)
                if not ok:
                    print(f"  failed to fetch {url}; download manually from {src['page']} into {d}")
                    return False
            _extract(out, os.path.join(d, "KT1" if fname.startswith("KT1") else "contents"))
        # normalise layout: KT1/u*.csv and contents/questions.csv (archives may contain __MACOSX/ or nested folders)
        q = [x for x in glob.glob(os.path.join(d, "**", "questions.csv"), recursive=True) if "__MACOSX" not in x]
        os.makedirs(os.path.join(d, "contents"), exist_ok=True)
        if q and os.path.abspath(q[0]) != os.path.abspath(os.path.join(d, "contents", "questions.csv")):
            shutil.copy(q[0], os.path.join(d, "contents", "questions.csv"))
        kt1 = os.path.join(d, "KT1")
        if not glob.glob(os.path.join(kt1, "u*.csv")):
            for sub in glob.glob(os.path.join(kt1, "**"), recursive=True):
                if os.path.isdir(sub) and "__MACOSX" not in sub and glob.glob(os.path.join(sub, "u1*.csv")):
                    for f in os.listdir(sub):
                        shutil.move(os.path.join(sub, f), kt1)
                    break
        return _have(d, src["files"])

    if name == "xes3g5m":
        out = os.path.join(d, "XES3G5M.zip")
        if not os.path.exists(out) and not _gdown(src["gdrive"][0], out):
            print(f"  failed; download manually from {src['page']} into {d}")
            return False
        _extract(out, d)
        if not os.path.isdir(os.path.join(d, "XES3G5M")):
            hits = glob.glob(os.path.join(d, "**", "kc_routes_map.json"), recursive=True)
            if hits:
                root = os.path.dirname(os.path.dirname(hits[0]))
                if os.path.abspath(root) != os.path.abspath(os.path.join(d, "XES3G5M")):
                    shutil.move(root, os.path.join(d, "XES3G5M"))
        return _have(d, src["files"])

    # manual datasets
    if src.get("optin_hf_files") and hf_allowed() and _fetch_verified(d, src["optin_hf_files"]):
        return True
    env = os.environ.get(src.get("env_url", ""), "")
    if env:
        out = os.path.join(d, "download.bin")
        if _http(env, out):
            _extract(out, d)
            for f in src["files"]:
                hits = glob.glob(os.path.join(d, "**", os.path.basename(f)), recursive=True)
                if hits and not os.path.exists(os.path.join(d, f)):
                    shutil.move(hits[0], os.path.join(d, f))
            if _have(d, src["files"]):
                return True
    print("\n" + "!" * 78 + f"\n[download] {name} requires a manual step:\n" + src["manual"].format(dir=os.path.abspath(d)) + "\n" + "!" * 78 + "\n")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--datasets", nargs="+", default=["assist2009", "assist2017", "junyi", "ednet", "xes3g5m"])
    a = ap.parse_args()
    status = {n: download(n, a.data_root) for n in a.datasets}
    print("\n[download] status:", status)


if __name__ == "__main__":
    main()
