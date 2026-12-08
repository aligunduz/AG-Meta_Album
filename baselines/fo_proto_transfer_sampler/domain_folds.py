"""Fixed domain-level folds for the transfer-sampler pilot.

Each fold assigns the ten Meta-Album domains to six meta-train, two
meta-validation and two meta-test domains. All three datasets of a domain
(Set-0, Set-1, Set-2) follow the domain's assignment. Large and Small Animals
always share a partition, as do Plants and Plant Diseases. Every domain is a
test domain once and a validation domain once. The assignments are fixed
before any run and are not changed after results are seen.

Folds 1 and 2 have the same six training domains. They differ only in which
pair selects the checkpoint and which pair is tested, so they are not
independent training sets.

Each fold directory holds one symbolic link per dataset, info/meta_splits.txt
with "meta-train", "meta-validation" and "meta-test" lists, and info/fold.json
with the fold number and the linked source folders. The repository's
prepare_datasets_information already reads a fixed "meta-validation" list (as
for miniImageNet), so a fold directory runs through the standard cdmetadl.run
and the Colab notebook unchanged.

In Colab (see README.md for the notebook cell):

    build_fold_dir(1, ["/content/meta_album_datasets/set0",
                       "/content/meta_album_datasets/set1",
                       "/content/meta_album_datasets/set2"],
                   "/content/meta_album_fold1", overwrite=True)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

# Domain -> (Set-0, Set-1, Set-2) dataset folder names.
DOMAINS: Dict[str, Tuple[str, str, str]] = {
    "large_animals": ("BRD", "DOG", "AWA"),
    "small_animals": ("PLK", "INS_2", "INS"),
    "plants": ("FLW", "PLT_NET", "FNG"),
    "plant_diseases": ("PLT_VIL", "MED_LF", "PLT_DOC"),
    "microscopy": ("BCT", "PNU", "PRT"),
    "remote_sensing": ("RESISC", "RSICB", "RSD"),
    "vehicles": ("CRS", "APL", "BTS"),
    "manufacturing": ("TEX", "TEX_DTD", "TEX_ALOT"),
    "human_actions": ("SPT", "ACT_40", "ACT_410"),
    "ocr": ("MD_MIX", "MD_5_BIS", "MD_6"),
}

# Closely related domains that always share a partition.
LINKED_DOMAINS: Tuple[Tuple[str, str], ...] = (
    ("large_animals", "small_animals"),
    ("plants", "plant_diseases"),
)

# Fixed before the pilot. The remaining six domains are the training domains.
FOLDS: Dict[int, Dict[str, Tuple[str, str]]] = {
    1: {"test": ("large_animals", "small_animals"),
        "valid": ("plants", "plant_diseases")},
    2: {"test": ("plants", "plant_diseases"),
        "valid": ("large_animals", "small_animals")},
    3: {"test": ("manufacturing", "remote_sensing"),
        "valid": ("ocr", "vehicles")},
    4: {"test": ("ocr", "vehicles"),
        "valid": ("microscopy", "human_actions")},
    5: {"test": ("microscopy", "human_actions"),
        "valid": ("manufacturing", "remote_sensing")},
}

SPLIT_KEYS = ("meta-train", "meta-validation", "meta-test")
SPLIT_FILE = "meta_splits.txt"
FOLD_FILE = "fold.json"


def dataset_to_domain() -> Dict[str, str]:
    """Map each of the 30 dataset folder names to its domain."""
    return {name: domain for domain, names in DOMAINS.items()
            for name in names}


def fold_domains(fold: int) -> Dict[str, Tuple[str, ...]]:
    """Train, validation and test domains of a fold."""
    if fold not in FOLDS:
        raise ValueError(f"Unknown fold {fold}; expected one of "
                         f"{sorted(FOLDS)}")
    held_out = set(FOLDS[fold]["test"]) | set(FOLDS[fold]["valid"])
    return {
        "train": tuple(d for d in DOMAINS if d not in held_out),
        "valid": tuple(FOLDS[fold]["valid"]),
        "test": tuple(FOLDS[fold]["test"]),
    }


def _datasets(domains: Iterable[str]) -> List[str]:
    return [name for domain in domains for name in DOMAINS[domain]]


def fold_split(fold: int) -> Dict[str, List[str]]:
    """Dataset lists of a fold in the meta_splits.txt format."""
    domains = fold_domains(fold)
    return {"meta-train": _datasets(domains["train"]),
            "meta-validation": _datasets(domains["valid"]),
            "meta-test": _datasets(domains["test"])}


def validate_folds() -> None:
    """Check the fixed assignment; raise AssertionError if it is broken."""
    names = [name for group in DOMAINS.values() for name in group]
    if len(DOMAINS) != 10 or len(names) != 30 or len(set(names)) != 30:
        raise AssertionError("Expected 10 domains with 30 unique datasets")
    test_uses = dict.fromkeys(DOMAINS, 0)
    valid_uses = dict.fromkeys(DOMAINS, 0)
    for fold, assignment in FOLDS.items():
        listed = list(assignment["test"]) + list(assignment["valid"])
        unknown = sorted(set(listed) - set(DOMAINS))
        if unknown:
            raise AssertionError(f"Fold {fold}: unknown domains {unknown}")
        if len(listed) != 4 or len(set(listed)) != 4:
            raise AssertionError(f"Fold {fold}: test and validation must be "
                                 "2 + 2 distinct domains")
        domains = fold_domains(fold)
        partition = {d: part for part, group in domains.items()
                     for d in group}
        for first, second in LINKED_DOMAINS:
            if partition[first] != partition[second]:
                raise AssertionError(f"Fold {fold} separates {first} and "
                                     f"{second}")
        for domain in domains["test"]:
            test_uses[domain] += 1
        for domain in domains["valid"]:
            valid_uses[domain] += 1
    for domain in DOMAINS:
        if test_uses[domain] != 1 or valid_uses[domain] != 1:
            raise AssertionError(f"{domain} must be a test domain once and a "
                                 "validation domain once")


def _is_dataset_dir(folder: Path) -> bool:
    return ((folder / "images").is_dir()
            and (folder / "info.json").is_file()
            and (folder / "labels.csv").is_file())


def locate_datasets(source_dirs: Sequence[str]
                    ) -> Tuple[Dict[str, Path], Dict[str, List[str]]]:
    """Find all 30 dataset folders. The first source folder that has a
    dataset wins; every match is returned so duplicates can be recorded."""
    roots = [Path(s).expanduser().resolve() for s in source_dirs]
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(f"Source directory not found: {root}")
    chosen: Dict[str, Path] = {}
    all_hits: Dict[str, List[str]] = {}
    missing = []
    for name in dataset_to_domain():
        hits = [root / name for root in roots if _is_dataset_dir(root / name)]
        if not hits:
            missing.append(name)
            continue
        chosen[name] = hits[0].resolve()
        all_hits[name] = [str(hit) for hit in hits]
    if missing:
        raise FileNotFoundError("Datasets not found in the source "
                                "directories: " + ", ".join(missing))
    return chosen, all_hits


def _load_json(file: Path):
    with open(file, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(file: Path, content) -> None:
    with open(file, "w", encoding="utf-8") as handle:
        json.dump(content, handle, indent=2)
        handle.write("\n")


def _matches(out: Path, split: Dict[str, List[str]],
             chosen: Dict[str, Path]) -> bool:
    split_file = out / "info" / SPLIT_FILE
    if not split_file.is_file() or _load_json(split_file) != split:
        return False
    links = {entry.name: entry for entry in out.iterdir()
             if entry.name != "info"}
    if set(links) != set(chosen):
        return False
    return all(links[name].is_symlink()
               and links[name].resolve() == chosen[name] for name in chosen)


def _clear_fold_dir(out: Path) -> None:
    """Remove only what build_fold_dir creates: dataset links and info/."""
    for entry in out.iterdir():
        if entry.is_symlink():
            entry.unlink()
        elif entry.name == "info" and entry.is_dir():
            for item in entry.iterdir():
                item.unlink()
            entry.rmdir()
        else:
            raise RuntimeError(f"Refusing to delete {entry}: not created by "
                               "build_fold_dir")


def build_fold_dir(fold: int, source_dirs: Sequence[str], output_dir: str,
                   overwrite: bool = False) -> Path:
    """Write one fold directory. An identical existing directory is reused."""
    validate_folds()
    split = fold_split(fold)
    chosen, all_hits = locate_datasets(source_dirs)
    out = Path(output_dir).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        if _matches(out, split, chosen):
            return out
        if not overwrite:
            raise FileExistsError(f"{out} already holds a different fold "
                                  "directory; use --overwrite to rebuild it")
        _clear_fold_dir(out)
    (out / "info").mkdir(parents=True, exist_ok=True)
    for name, target in chosen.items():
        os.symlink(target, out / name, target_is_directory=True)
    _write_json(out / "info" / SPLIT_FILE, split)
    domains = fold_domains(fold)
    _write_json(out / "info" / FOLD_FILE, {
        "fold": fold,
        "domains": {part: list(group) for part, group in domains.items()},
        "sources": {name: str(target) for name, target in chosen.items()},
        "duplicates": {name: hits for name, hits in all_hits.items()
                       if len(hits) > 1},
    })
    return out


def read_fold_splits(input_dir: str) -> Tuple[int, Dict[str, List[str]]]:
    """Read a fold directory and check it against the fixed assignment."""
    info = Path(input_dir).expanduser().resolve() / "info"
    split_file, fold_file = info / SPLIT_FILE, info / FOLD_FILE
    if not split_file.is_file() or not fold_file.is_file():
        raise FileNotFoundError(f"{info} lacks {SPLIT_FILE} or {FOLD_FILE}; "
                                "build the fold directory with "
                                "domain_folds.py")
    split = _load_json(split_file)
    fold = int(_load_json(fold_file)["fold"])
    expected = fold_split(fold)
    if {key: split.get(key) for key in SPLIT_KEYS} != expected:
        raise ValueError(f"{split_file} does not match the fixed assignment "
                         f"of fold {fold}")
    return fold, expected


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Build fixed domain-level fold directories.")
    parser.add_argument("--source_dirs", nargs="+", required=True,
                        help="Folders that contain the 30 Meta-Album dataset "
                             "folders, searched in this order.")
    parser.add_argument("--output_root", default="/content",
                        help="Fold k is written to "
                             "<output_root>/meta_album_fold<k>.")
    parser.add_argument("--fold", default="all", help="1-5 or 'all'.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    validate_folds()
    folds = sorted(FOLDS) if args.fold == "all" else [int(args.fold)]
    for fold in folds:
        out = build_fold_dir(fold, args.source_dirs,
                             os.path.join(args.output_root,
                                          f"meta_album_fold{fold}"),
                             args.overwrite)
        domains = fold_domains(fold)
        print(f"fold{fold}: {out}")
        for part in ("train", "valid", "test"):
            print(f"  {part:5s}: {', '.join(domains[part])}")


if __name__ == "__main__":
    main()
