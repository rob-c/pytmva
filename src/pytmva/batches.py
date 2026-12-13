"""``ROOT.Experimental.ML.RDataLoader``: an ``RDataFrame``'s entries as batches for training.

The frame's columns - each vector column spread over ``max_vec_sizes``
columns ``name_0``, ``name_1``..., padded with zeros - are read once into a
table of ``float32``; ``train_test_split(test_size)`` keeps the last share
for validation, and each side's ``as_numpy()`` yields its batches, in a
fresh shuffled order each epoch when ``shuffle``, the short last batch
dropped when ``drop_remainder``. A ``target`` (and ``weights``) come as
batches of their own beside the inputs. ``as_torch()`` gives the same batches
as PyTorch's tensors and ``as_tensorflow()`` as a TensorFlow dataset, which
wants every batch of one size, so that a short last one is filled with zeros.

ROOT reads a few clusters at a time and shuffles those; here the whole frame
is read, so ``batches_in_memory``, which bounds that, is taken and not needed.

A list of frames is read as one long frame, unless ``load_eager``: then it
is split frame by frame - each keeps its own share for validation, after
shuffling its entries when ``shuffle`` - and the sides are joined in the
list's order. Two frames can be balanced: with
``sampling_type="undersampling"`` the larger (majority) one is cut to
``len(minority) / sampling_ratio`` entries, refused when it has too few
unless ``replacement`` lets it repeat; with ``"oversampling"`` the smaller
one is repeated to ``sampling_ratio * len(majority)`` entries. Sampled frames
are split frame by frame, eagerly or not. The sampled
frame comes first, as ROOT's loader gives it.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["FormattedLoader", "RDataLoader"]

#: The ways two frames' entries are balanced against each other.
SAMPLINGS = ("undersampling", "oversampling")


def _names(value: Any) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


def _spread(column: Any, width: int, padding: float) -> Any:
    """A vector column as ``width`` columns, each row padded or cut short."""
    made = np.full((len(column), width), padding, dtype=np.float32)
    for row, values in enumerate(column):
        found = np.asarray(values, dtype=np.float32)[:width]
        made[row, : len(found)] = found
    return made


def _inputs(found: dict[str, Any], names: list[str], sizes: dict[str, Any], padding: float) -> Any:
    """The input columns as one table, a vector's spread over several of them."""
    parts = [
        _spread(found[name], int(sizes[name]), padding)
        if name in sizes
        else np.asarray(found[name], dtype=np.float32)[:, None]
        for name in names
    ]
    return np.hstack(parts) if parts else np.zeros((0, 0), dtype=np.float32)


def _stacked(found: dict[str, Any], names: list[str]) -> Any:
    """The named columns side by side as ``float32``, or ``None`` for no names."""
    if not names:
        return None
    return np.column_stack([np.asarray(found[name], dtype=np.float32) for name in names])


def _joined(tables: list[Any]) -> Any:
    """The frames' tables one after another, or ``None`` when they have none."""
    return None if tables[0] is None else np.concatenate(tables)


def _count(value: float) -> int:
    """How many entries a ratio asks for - ``3 / 0.2`` is 15, though a float makes it 15.000…2."""
    return int(round(value, 9))


def _cycled(rows: Any, count: int) -> Any:
    """``count`` of ``rows``, from the first, starting over when they run out."""
    return np.take(rows, np.arange(count), mode="wrap")


class FormattedLoader:
    """Batches in one library's arrays, gone through afresh each time they are asked for."""

    def __init__(self, batches: _Batches, convert: Callable[[Any], Any]) -> None:
        self._batches, self._convert = batches, convert
        self._epoch: Iterator[Any] | None = None

    def __iter__(self) -> Iterator[Any]:
        for parts in self._batches.parts_of_batches():
            made = tuple(self._convert(part) for part in parts)
            yield made[0] if len(made) == 1 else made

    def __next__(self) -> Any:
        """The next batch of an epoch of its own, for whoever wants one at a time."""
        if self._epoch is None:
            self._epoch = iter(self)
        return next(self._epoch)


class _Batches:
    """Entries batched as the loader says: ``as_numpy`` and how many batches it gives."""

    loader: RDataLoader

    @property
    def rows(self) -> Any:
        raise NotImplementedError

    def started(self) -> None:
        """Batches are asked for: what a loader remembers and a split, made already, need not."""

    def counted(self, what: str) -> None:
        """May ``what`` be asked yet? Of a split it always may."""

    @property
    def num_batches(self) -> int:
        """The batches of one epoch."""
        self.counted("num_batches")
        count, size = len(self.rows), self.loader.batch_size
        return count // size if self.loader.drop_remainder else -(-count // size)

    @property
    def last_batch_no_of_rows(self) -> int:
        """The rows in the short last batch - none when it is dropped, or there is none."""
        self.counted("last_batch_no_of_rows")
        return 0 if self.loader.drop_remainder else len(self.rows) % self.loader.batch_size

    def parts_of_batches(self) -> Iterator[list[Any]]:
        """Each batch of one epoch: the inputs, then the targets and the weights if there are."""
        loader = self.loader
        order = self.rows
        if loader.shuffle:
            order = loader.random.permutation(order)
        size = loader.batch_size
        end = len(order) - len(order) % size if loader.drop_remainder else len(order)
        tables = [one for one in (loader.inputs, loader.targets, loader.weights) if one is not None]
        for start in range(0, end, size):
            picked = order[start : start + size]
            yield [table[picked] for table in tables]

    def as_numpy(self) -> FormattedLoader:
        """The batches as NumPy's arrays."""
        self.started()
        return FormattedLoader(self, lambda part: part)

    def as_torch(self, device: Any = None) -> FormattedLoader:
        """The batches as PyTorch's tensors, on a device if one is named."""
        self.started()
        torch = importlib.import_module("torch")
        return FormattedLoader(self, lambda part: torch.as_tensor(part, device=device))

    def as_tensorflow(self) -> Any:
        """A ``tf.data.Dataset`` of the batches, every one of the loader's batch size."""
        self.started()
        tensorflow = importlib.import_module("tensorflow")
        loader = self.loader
        size = loader.batch_size

        def filled(part: Any) -> Any:
            return tensorflow.constant(np.pad(part, ((0, size - len(part)), (0, 0))))

        signature = tuple(
            tensorflow.TensorSpec(shape=(size, table.shape[1]), dtype=tensorflow.float32)
            for table in (loader.inputs, loader.targets, loader.weights)
            if table is not None
        )
        batches = FormattedLoader(self, filled)
        return tensorflow.data.Dataset.from_generator(
            lambda: batches, output_signature=signature if len(signature) > 1 else signature[0]
        )

    @property
    def columns(self) -> list[str]:
        """Every column that is loaded, a vector's spread over several."""
        return self.loader.all_columns

    @property
    def train_columns(self) -> list[str]:
        """The inputs: the columns that are neither target nor weight."""
        return self.loader.input_columns

    @property
    def target_columns(self) -> list[str]:
        return self.loader.targeted

    @property
    def weights_column(self) -> str:
        """The weights' column, empty where there is none."""
        return self.loader.weighting


class _Split(_Batches):
    """One side of the split: its rows, and the batches ``as_numpy`` makes of them."""

    def __init__(self, loader: RDataLoader, rows: Any) -> None:
        self.loader, self._rows = loader, rows

    @property
    def rows(self) -> Any:
        return self._rows


def _checked(what: str, wanted: list[str], names: list[str]) -> None:
    """Every target and weight must be among the columns, or ROOT's complaint is made."""
    if not set(wanted) <= set(names):
        raise ValueError(
            f"Provided {what} not in given columns: \n{what} => "
            f"                            {wanted[0] if len(wanted) == 1 else wanted}\n"
            f"columns => {names}"
        )


def _spread_names(names: list[str], sizes: dict[str, Any]) -> list[str]:
    """The columns' names, a vector's as many as it is spread over."""
    made = []
    for name in names:
        made += [f"{name}_{i}" for i in range(int(sizes[name]))] if name in sizes else [name]
    return made


@dataclass(frozen=True)
class _Wanted:
    """Which columns are loaded, and what each is for."""

    columns: list[str]
    targets: list[str]
    weights: list[str]
    sizes: dict[str, Any]
    padding: float

    def names(self, frame: Any) -> list[str]:
        """The columns to load - all there are, unless some are named."""
        names = self.columns or [str(name) for name in frame.GetColumnNames()]
        _checked("target", self.targets, names)
        if self.weights and not self.targets:
            raise ValueError("Weights can only be used when a target is provided")
        _checked("weights", self.weights, names)
        return names

    def read(self, frame: Any) -> tuple[Any, Any, Any, tuple[list[str], list[str]]]:
        """One frame's inputs, targets and weights as tables, and its columns' names."""
        names = self.names(frame)
        found = frame.AsNumpy(names)
        inputs = [name for name in names if name not in (*self.targets, *self.weights)]
        table = _inputs(found, inputs, self.sizes, self.padding)
        columns = (_spread_names(inputs, self.sizes), _spread_names(names, self.sizes))
        return table, _stacked(found, self.targets), _stacked(found, self.weights), columns


class RDataLoader(_Batches):
    """``RDataLoader(rdataframes, batch_size, batches_in_memory, columns, max_vec_sizes, ...)``.

    ``rdataframes`` may be a list of frames, each split on its own; batching the
    loader itself, unsplit, gives every entry.
    """

    #: The rows of each frame - or of all of them, read as one - that a split divides.
    parts: list[Any]

    def __init__(
        self,
        rdataframes: Any,
        batch_size: int = 64,
        batches_in_memory: int = 10,
        columns: Any = None,
        max_vec_sizes: Any = None,
        vec_padding: float = 0.0,
        target: Any = None,
        weights: Any = None,
        shuffle: bool = True,
        drop_remainder: bool = True,
        set_seed: int = 0,
        **options: Any,
    ) -> None:
        self.loader = self
        self.batch_size, self.shuffle = int(batch_size), bool(shuffle)
        self.batches_in_memory = int(batches_in_memory)
        self.drop_remainder = bool(drop_remainder)
        self.random = np.random.default_rng(set_seed or None)
        self.test_size: float | None = None
        frames = list(rdataframes) if isinstance(rdataframes, (list, tuple)) else [rdataframes]
        self._sampling(len(frames), options)
        self.targeted, weighted = _names(target), _names(weights)
        self.weighting = weighted[0] if weighted else ""
        sizes = dict(max_vec_sizes or {})
        wanted = _Wanted(_names(columns), self.targeted, weighted, sizes, float(vec_padding))
        self._load([wanted.read(frame) for frame in frames])
        if self.sampling is None and not options.get("load_eager", False):
            # Read lazily, ROOT's loader streams the frames as one, and splits them as one.
            self.parts = [np.concatenate(self.parts)]

    def _load(self, read: list[tuple[Any, Any, Any, tuple[list[str], list[str]]]]) -> None:
        """The frames' tables one after another, and the rows each frame has among them."""
        self.input_columns, self.all_columns = read[0][3]
        self.inputs = np.concatenate([inputs for inputs, _, _, _ in read])
        self.targets = _joined([targets for _, targets, _, _ in read])
        self.weights = _joined([weighted for _, _, weighted, _ in read])
        ends = np.cumsum([len(inputs) for inputs, _, _, _ in read])
        self.parts = [
            np.arange(end - len(part[0]), end) for end, part in zip(ends, read, strict=True)
        ]

    def _sampling(self, frames: int, options: dict[str, Any]) -> None:
        """How two frames are balanced: ``sampling_type``, ``sampling_ratio``, ``replacement``."""
        self.sampling = options.get("sampling_type") or None
        self.ratio = float(options.get("sampling_ratio", 1.0))
        self.replacement = bool(options.get("replacement", False))
        if self.sampling is None:
            return
        if self.sampling not in SAMPLINGS:
            raise ValueError(
                f"sampling_type {self.sampling!r} is neither 'undersampling' nor 'oversampling', "
                "the two ways the loader balances its frames"
            )
        if frames != 2:
            raise ValueError(
                f"sampling balances two frames, a majority and a minority, and was given {frames}"
            )

    @property
    def rows(self) -> Any:
        return self._sampled(list(self.parts))

    def started(self, test_size: float = 0.0) -> None:
        """The loader is read one way: whole, or split once at one place."""
        if self.test_size is None:
            self.test_size = test_size
        elif self.test_size != test_size:
            raise RuntimeError(
                f"RDataLoader was already initialised with test_size={self.test_size}. "
                "Create a new RDataLoader to use a different split."
            )

    def counted(self, what: str) -> None:
        if self.test_size is None:
            raise RuntimeError(
                f"{what} is available after the first call to "
                "as_torch / as_numpy / as_tensorflow / train_test_split."
            )

    def train_test_split(self, test_size: float = 0.2) -> tuple[_Split, _Split]:
        """The entries divided in two, ``test_size`` of them held back for validation."""
        if not 0.0 < test_size < 1.0:
            raise ValueError(f"test_size must be in (0.0, 1.0), got {test_size}")
        self.started(test_size)
        trains, tests = [], []
        for part in self.parts:
            rows = self.random.permutation(part) if self.shuffle else part
            kept = len(rows) - int(len(rows) * float(test_size))
            trains.append(rows[:kept])
            tests.append(rows[kept:])
        return _Split(self, self._sampled(trains)), _Split(self, self._sampled(tests))

    def _sampled(self, parts: list[Any]) -> Any:
        """The frames' rows joined - balanced first, when two frames are sampled."""
        if self.sampling is None:
            return np.concatenate(parts)
        minor, major = sorted(range(2), key=lambda i: len(self.parts[i]))
        if self.sampling == "oversampling":
            count = _count(self.ratio * len(parts[major]))
            return np.concatenate([_cycled(parts[minor], count), parts[major]])
        count = _count(len(parts[minor]) / self.ratio)
        if count > len(parts[major]) and not self.replacement:
            raise ValueError(
                "The sampling_ratio is too low: not enough entries in the majority class to "
                f"sample from. {count} are needed and {len(parts[major])} are there; raise "
                "the ratio, or sample with replacement=True"
            )
        return np.concatenate([_cycled(parts[major], count), parts[minor]])
