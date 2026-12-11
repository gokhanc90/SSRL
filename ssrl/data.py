"""Datasets: ASSET and TurkCorpus test sets and ASSET validation set (files bundled with easse), Med-EASi test split.
The files are read as easse reads them (stripped lines), so this module needs only the easse package folder."""
import glob
import hashlib
import os
import re

import easse

EASSE_DATA = os.path.join(os.path.dirname(easse.__file__), "resources", "data")
TEST_FILES = {   # the files of easse's 'asset_test' and 'turkcorpus_test'; both have the same 359 sources
    "asset": ("test_sets/asset/asset.test.orig", [f"test_sets/asset/asset.test.simp.{i}" for i in range(10)]),
    "turkcorpus": ("test_sets/turkcorpus/test.truecase.detok.orig",
                   [f"test_sets/turkcorpus/test.truecase.detok.simp.{i}" for i in range(8)]),
}
CLASSIC_SYSTEMS = ["Hybrid", "Dress", "Dress-Ls", "ACCESS"]          # TurkCorpus test outputs shipped with easse
MEDEASI_DIR = "data/medeasi"
MEDEASI_SHA256_PREFIX = "81d602b379fabaa0"                           # test.csv of the Hugging Face dataset


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f]


def write_lines(path, lines):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def load_test(dataset):
    """Sources and references; the references are one list per annotator, each aligned with the sources."""
    if dataset == "medeasi":
        return (read_lines(os.path.join(MEDEASI_DIR, "medeasi.test.src")),
                [read_lines(os.path.join(MEDEASI_DIR, "medeasi.test.ref"))])
    orig, refs = TEST_FILES[dataset]
    return read_lines(os.path.join(EASSE_DATA, orig)), [read_lines(os.path.join(EASSE_DATA, r)) for r in refs]


def classic_output(name):
    return read_lines(os.path.join(EASSE_DATA, "system_outputs", "turkcorpus", "test", name))


def systems_to_score(folder, dataset, sources):
    """name -> (outputs, is_classic): every .txt file under folder, plus the classic systems (ASSET/TurkCorpus) or
    the unchanged sources as 'identity' (Med-EASi)."""
    found = {os.path.splitext(os.path.basename(p))[0]: (read_lines(p), False)
             for p in sorted(glob.glob(os.path.join(folder, "**", "*.txt"), recursive=True))}
    if dataset == "medeasi":
        found["identity"] = (list(sources), False)
    else:
        found.update({name: (classic_output(name), True) for name in CLASSIC_SYSTEMS})
    return found


PTB = {"-lrb-": "(", "-rrb-": ")", "-lsb-": "[", "-rsb-": "]", "-lcb-": "{", "-rcb-": "}", "``": '"', "''": '"'}


def detokenize(s):
    """For the tokenised, lower-cased classic outputs (before NLI, CoLA and LENS); they are not recased."""
    for k, v in PTB.items():
        s = s.replace(k, v)
    s = re.sub(r" ([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{$]) ", r"\1", s)
    s = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s)
    s = re.sub(r'" (.*?) "', r'"\1"', s)
    return s.strip()


def load_asset_valid():
    """ASSET validation set (2000 sources, 10 references); the files bundled with easse are identical to those of
    the ASSET repository."""
    folder = os.path.join(EASSE_DATA, "test_sets", "asset")
    return (read_lines(os.path.join(folder, "asset.valid.orig")),
            [read_lines(os.path.join(folder, f"asset.valid.simp.{i}")) for i in range(10)])


def training_items():
    """(index, source, [10 references]) of the ASSET validation sources with 5 < words < 100 (RL and SFT)."""
    src, refs = load_asset_valid()
    items = [(i, s, [refs[r][i] for r in range(10)]) for i, s in enumerate(src)]
    return [it for it in items if 5 < len(it[1].split()) < 100]


def prepare_medeasi(test_csv):
    """Writes the Med-EASi test split to MEDEASI_DIR, one text per line: column Expert = source, column Simple =
    reference, whitespace runs collapsed to one space."""
    import pandas as pd
    with open(test_csv, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    assert digest.startswith(MEDEASI_SHA256_PREFIX), f"unexpected test.csv (sha256 {digest[:16]})"
    df = pd.read_csv(test_csv)
    norm = lambda x: re.sub(r"\s+", " ", str(x)).strip()
    src, ref = [norm(x) for x in df["Expert"]], [norm(x) for x in df["Simple"]]
    assert len(src) == len(ref) == 300 and all(src) and all(ref)
    write_lines(os.path.join(MEDEASI_DIR, "medeasi.test.src"), src)
    write_lines(os.path.join(MEDEASI_DIR, "medeasi.test.ref"), ref)


if __name__ == "__main__":       # python -m ssrl.data <path to Med-EASi test.csv>
    import sys
    prepare_medeasi(sys.argv[1])
    print(f"written: {MEDEASI_DIR}/medeasi.test.src and medeasi.test.ref")
