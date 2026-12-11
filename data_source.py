"""Create bounded, deterministic month-by-service samples from daily flow shards."""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd

REPO = "Lystea/CESNET-TLS-YEAR22-PARQUET"
# Dataset commit used for the reported results; pass --revision main for the newest.
PINNED_REVISION = "bc3e2a48158d481837c9a9427c2de8f747001e7a"
# Arguments that determine the sample; a cache is reused only if all of them match.
SAMPLING_KEYS = ("day_of_month", "days_per_month", "train_cap", "test_cap", "seed", "revision")
COLUMNS = ["label_service", "ppi_ipt", "ppi_dir", "ppi_size"]
MONTHS = [f"2022-{month:02d}" for month in range(1, 13)]


def date_from_path(path):
    match = re.search(r"(2022)[-_/]?(0[1-9]|1[0-2])[-_/]?([0-3][0-9])", str(path))
    return "-".join(match.groups()) if match else None


def encode(frame):
    x = np.zeros((len(frame), 3, 30), dtype=np.float32)
    for channel, column in enumerate(COLUMNS[1:]):
        for row, packets in enumerate(frame[column]):
            if packets is not None:
                values = np.asarray(packets[:30], dtype=np.float32)
                if channel != 1:
                    values = np.log1p(np.maximum(values, 0))
                x[row, channel, :len(values)] = values
    if not np.isfinite(x).all():
        raise ValueError("Packet features contain non-finite values")
    return x


def samples(local, days, train_cap, test_cap, seed, revision, day_of_month=None):
    import pyarrow.parquet as pq

    if local:
        paths = [str(p) for p in Path(local).rglob("*.parquet")]
    else:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        revision = api.dataset_info(REPO, revision=revision).sha
        paths = api.list_repo_files(REPO, repo_type="dataset", revision=revision)
    rng = np.random.default_rng(seed)
    vocabulary = None
    provenance = {"source": REPO, "revision": revision, "shards": {}, "sha256": {}}
    for month in MONTHS:
        candidates = sorted(p for p in paths if p.endswith(".parquet")
                            and (date_from_path(Path(p).name) or "").startswith(month))
        if day_of_month is not None:
            candidates = [p for p in candidates if int(date_from_path(Path(p).name)[-2:]) == day_of_month]
        if not candidates:
            raise ValueError(f"No date-named parquet shards found for {month}")
        if days and len(candidates) > days:
            indices = np.linspace(0, len(candidates) - 1, days + 2, dtype=int)[1:-1]
            candidates = [candidates[i] for i in indices]
        provenance["shards"][month] = [Path(p).name if local else p for p in candidates]
        counts = {}
        reservoirs = {}
        cap = train_cap if vocabulary is None else test_cap
        for source in candidates:
            print(f"Reading {source}", flush=True)
            file = source if local else hf_hub_download(
                REPO, source, repo_type="dataset", revision=revision
            )
            with open(file, "rb") as stream:
                provenance["sha256"][Path(source).name] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
            parquet = pq.ParquetFile(file)
            resolved = {name.lower(): name for name in parquet.schema_arrow.names}
            for batch in parquet.iter_batches(columns=[resolved[c] for c in COLUMNS],
                                              batch_size=65_536):
                frame = batch.to_pandas()
                frame.columns = frame.columns.str.lower()
                frame = frame.dropna(subset=["label_service"])
                frame = frame[~frame.label_service.str.contains("background", case=False)]
                if vocabulary is not None:
                    frame = frame[frame.label_service.isin(vocabulary)]
                frame = frame.assign(priority=rng.random(len(frame)))
                for label, group in frame.groupby("label_service", sort=False):
                    counts[label] = counts.get(label, 0) + len(group)
                    group = group.nsmallest(cap, "priority")
                    previous = reservoirs.get(label)
                    if previous is not None:
                        group = pd.concat([previous, group]).nsmallest(cap, "priority")
                    reservoirs[label] = group
        if vocabulary is None:
            vocabulary = sorted(counts, key=lambda label: (-counts[label], label))[:50]
            if len(vocabulary) < 50:
                raise ValueError("January needs at least 50 labeled services")
        groups = [reservoirs[label] for label in vocabulary if label in reservoirs]
        if not groups:
            raise ValueError(f"No selected service present in {month}")
        frame = pd.concat(groups, ignore_index=True)
        yield month, encode(frame), frame.label_service.to_numpy(dtype=str), vocabulary, provenance


def smoke_samples(seed):
    """Synthetic fixture for pipeline checks only."""
    rng = np.random.default_rng(seed)
    labels = np.array([f"synthetic-{i:02d}" for i in range(50)])
    provenance = {"source": "synthetic pipeline fixture", "shards": {}}
    for index, month in enumerate(MONTHS):
        y = np.repeat(labels, 20 if index == 0 else 6)
        x = rng.normal(0, .25, (len(y), 3, 30)).astype(np.float32)
        x[:, 0, :10] += np.repeat(np.arange(50) / 8, len(y) // 50)[:, None]
        x[:, 2, 20:] += index / 10
        yield month, x, y, labels.tolist(), provenance


def add_sampling_arguments(parser):
    """Command-line options shared by sample.py and run.py."""
    parser.add_argument("--data-dir", help="Directory of date-named local parquet shards")
    parser.add_argument("--revision", default=PINNED_REVISION,
                        help="Hugging Face dataset commit (default: the one used in the report)")
    parser.add_argument("--days-per-month", type=int, default=2,
                        help="Evenly spaced daily shards per month. Use 0 for all days.")
    parser.add_argument("--day-of-month", type=int, choices=range(1, 32),
                        metavar="1–31", help="Use one fixed calendar day per month")
    parser.add_argument("--train-cap", type=int, default=10_000)
    parser.add_argument("--test-cap", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", type=Path, default=Path("cache/sample.npz"),
                        help="Where the sampled flows are saved and reused")


def sampling_config(args):
    return {key: getattr(args, key) for key in SAMPLING_KEYS}


def save_sample(path, months, config):
    """Write materialized (month, x, labels, vocabulary, provenance) tuples to one .npz file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for month, x, labels, _, _ in months:
        arrays[f"{month}/x"] = x
        arrays[f"{month}/labels"] = labels
    _, _, _, vocabulary, provenance = months[-1]
    meta = {"config": config, "months": [m[0] for m in months],
            "vocabulary": vocabulary, "provenance": provenance}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)
    print(f"Saved sample to {path}", flush=True)


def load_sample(path, config):
    """Yield the cached months in the same form as samples(), after checking the configuration."""
    with np.load(path) as stored:
        meta = json.loads(str(stored["meta"]))
        if meta["config"] != config:
            mismatched = sorted(k for k in config if meta["config"].get(k) != config[k])
            raise ValueError(f"{path} was sampled with different {', '.join(mismatched)}. "
                             "Delete it or pass another --cache path.")
        print(f"Loaded cached sample from {path}", flush=True)
        for month in meta["months"]:
            yield (month, stored[f"{month}/x"], stored[f"{month}/labels"],
                   meta["vocabulary"], meta["provenance"])


def sample_months(args):
    """Return all sampled months, reading the cache when it matches and writing it otherwise."""
    config = sampling_config(args)
    if args.cache and args.cache.exists():
        return list(load_sample(args.cache, config))
    months = list(samples(args.data_dir, args.days_per_month, args.train_cap,
                          args.test_cap, args.seed, args.revision, args.day_of_month))
    if args.cache:
        save_sample(args.cache, months, config)
    return months
