"""Practice tasks: the only tasks that train w and b.

Each pair holds one task from a random TRAINING dataset (familiar) and one from a
random VALIDATION dataset (new: it never trains the encoder, U, V or GateNet). Both
are any-way any-shot, like the test, so the pair differs in familiarity and not in
the range of task shapes. Meta-test datasets are never used.
"""
from cdmetadl.ingestion.data_generator import CompetitionDataLoader

ANY_SHAPE = dict(N=None, min_N=2, max_N=20, k=None, min_k=1, max_k=20,
                 query_images_per_class=20)
GROUPS = ("familiar", "new")
SEEDS = dict(familiar=70098, new=80098)


def datasets_of(generator, depth=5):
    """The datasets behind a runner generator.

    The runner passes only `loader.generator`, a function that holds its
    CompetitionDataLoader. Wrappers around that function are followed too."""
    pending, seen = [(generator, depth)], set()
    while pending:
        item, left = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, CompetitionDataLoader):
            return item.datasets
        if left == 0:
            continue
        inner = [getattr(item, name, None) for name in ("__self__", "func", "__wrapped__")]
        for cell in getattr(item, "__closure__", None) or ():
            try:
                inner.append(cell.cell_contents)
            except ValueError:  # empty cell
                pass
        pending.extend((value, left - 1) for value in inner if value is not None)
    raise ValueError("Cannot reach the datasets of this generator; practice tasks need the "
                     "CompetitionDataLoader of the unchanged runner")


def practice_streams(train_datasets, valid_datasets, seeds=SEEDS):
    datasets = dict(familiar=train_datasets, new=valid_datasets)
    overlap = {d.name for d in train_datasets} & {d.name for d in valid_datasets}
    if overlap:
        raise ValueError(f"Validation datasets also train the encoder: {sorted(overlap)}")
    # Own random generators: the ordinary training and validation tasks do not change.
    return {group: CompetitionDataLoader(datasets[group], ANY_SHAPE, seeds[group])
            .generator(10 ** 9) for group in GROUPS}
