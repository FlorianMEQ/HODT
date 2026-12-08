"""Convenient views over detection results.

The engine wraps what the detectors return, without changing it:

- a :class:`DetectedObject` is still the ``dict`` built by the detector (every key
  still works), with attribute access, links to its parent and children, and the
  values of any dataset variable on its voxels;
- an :class:`ObjectList` is the ``list`` of the objects of one level;
- a :class:`TimeStep` is the ``dict`` of one timestep, with one attribute per level;
- :class:`Results` is the ``list`` of timesteps returned by the engine.

::

    step = results[0]
    for core in step.core:                  # objects of level "core"
        core.W.max()                        # W on the core's voxels
        core.parent.object_id               # the MCS that contains it
    step.core.to_dataframe("parent_object_id", "n_voxels", "W.max")
    results.core                            # cores of every timestep
"""
from __future__ import annotations

import re

import numpy as np

_REDUCERS = {
    "max": np.nanmax,
    "min": np.nanmin,
    "mean": np.nanmean,
    "median": np.nanmedian,
    "sum": np.nansum,
    "std": np.nanstd,
}
_PERCENTILE = re.compile(r"^p(\d+(?:\.\d+)?)$")  # "p90" -> 90th percentile
_MISSING = object()


def _plain(value):
    """0-d numpy result -> Python float; arrays unchanged."""
    return float(value) if np.ndim(value) == 0 else value


def reduce_values(values, how):
    """Reduce an array with a reducer name ("max", "mean", "p90", ...) or a callable; NaN are ignored."""
    values = np.asarray(values)
    if callable(how):
        return how(values)
    if how in _REDUCERS:
        return _plain(_REDUCERS[how](values))
    match = _PERCENTILE.match(str(how))
    if match:
        return _plain(np.nanpercentile(values, float(match.group(1))))
    raise ValueError(f"Unknown reducer '{how}' (use one of {sorted(_REDUCERS)}, 'p<q>' or a callable)")


def _is_reducer(how):
    return how in _REDUCERS or bool(_PERCENTILE.match(how))


class FieldValues(np.ndarray):
    """Values of one variable on the voxels of one object.

    A numpy array whose ``max``, ``min``, ``mean``, ``sum`` and ``std`` ignore NaN
    and return a Python ``float`` when they reduce everything. ``name`` is the variable.
    """

    def __new__(cls, values, name=None):
        obj = np.asarray(values).view(cls)
        obj.name = name
        return obj

    def __array_finalize__(self, obj):
        self.name = getattr(obj, "name", None)

    def _reduce(self, how, axis=None, **kwargs):
        return _plain(_REDUCERS[how](self.view(np.ndarray), axis=axis, **kwargs))

    def max(self, axis=None, **kwargs):
        return self._reduce("max", axis, **kwargs)

    def min(self, axis=None, **kwargs):
        return self._reduce("min", axis, **kwargs)

    def mean(self, axis=None, **kwargs):
        return self._reduce("mean", axis, **kwargs)

    def sum(self, axis=None, **kwargs):
        return self._reduce("sum", axis, **kwargs)

    def std(self, axis=None, **kwargs):
        return self._reduce("std", axis, **kwargs)

    def median(self, axis=None):
        return self._reduce("median", axis)

    def percentile(self, q, axis=None):
        return _plain(np.nanpercentile(self.view(np.ndarray), q, axis=axis))


class FieldSource:
    """Reads the variables of one timestep dataset with the vertical selection of one level.

    ``cache`` is shared by every level of the timestep: each (variable, selection)
    is read once, on first access.
    """

    __slots__ = ("dataset", "vertical_dim", "z_index", "cache")

    def __init__(self, dataset, vertical_dim="level", z_index=None, cache=None):
        self.dataset = dataset
        self.vertical_dim = vertical_dim
        self.z_index = None if z_index is None else np.asarray(z_index, dtype=np.int64)
        self.cache = {} if cache is None else cache

    def has(self, name):
        try:
            return self.dataset is not None and name in self.dataset
        except TypeError:
            return False

    def variables(self):
        try:
            return list(self.dataset.data_vars)
        except AttributeError:
            return []

    def field(self, name):
        if not self.has(name):
            raise KeyError(f"Variable '{name}' is not in the dataset")
        select = None if self.z_index is None else self.z_index.tobytes()
        key = (name, self.vertical_dim, select)
        if key not in self.cache:
            da = self.dataset[name]
            if self.z_index is not None and self.vertical_dim in da.dims:
                da = da.isel({self.vertical_dim: self.z_index})
            arr = np.asarray(da.values)
            arr.setflags(write=False)
            self.cache[key] = arr
        return self.cache[key]


class Levels(dict):
    """Mapping level name -> :class:`ObjectList`, also readable as attributes (``levels.core``)."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"No level '{name}' (levels: {list(self)})") from None

    def __dir__(self):
        return [*super().__dir__(), *self.keys()]

    def __repr__(self):
        return "Levels(" + ", ".join(f"{k}={len(v)}" for k, v in self.items()) + ")"


class DetectedObject(dict):
    """One detected object: the detector's ``dict``, plus shortcuts.

    - ``obj.area_km2`` is ``obj["area_km2"]``: any key reads as an attribute;
    - ``obj.W`` / ``obj["W"]`` / ``obj.field("W")``: values of dataset variable ``W``
      on the object (:class:`FieldValues`, so ``obj.W.max()`` is a float). A 3D variable
      is read on the voxels of a 3D object, on the columns below a 2D object (shape
      ``(nz, n)``); a 2D variable is read on the footprint (``indices_2d``);
    - ``obj.stat("W", "max")``: the same, reduced;
    - ``obj.parent``, ``obj.children.<level>``: the hierarchy of the same timestep;
    - ``obj.voxel_index``: ``(z, y, x)`` index arrays in the *full* dataset grid.

    Keys win over variables: ``obj["area_km2"]`` is never read from the dataset.
    ``obj.get("W")`` does not read the dataset either (it stays ``dict.get``).
    """

    __slots__ = ("_source", "parent", "children")

    def __init__(self, data=(), source=None, child_levels=()):
        super().__init__(data)
        self._source = source
        self.parent = None
        self.children = Levels({name: ObjectList(name=name) for name in child_levels})

    # dict protocol ---------------------------------------------------------
    def __missing__(self, key):
        if isinstance(key, str) and self._source is not None and self._source.has(key):
            return self.field(key)
        raise KeyError(key)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                f"{self.get('level', 'object')} {self.get('object_id', '')!s} has no key or variable '{name}'"
            ) from None

    def __reduce__(self):
        # Pickling keeps the detector's dict only (no dataset, no links).
        return (dict, (dict(self),))

    def __dir__(self):
        extra = list(self.keys())
        if self._source is not None:
            extra += self._source.variables()
        return [*super().__dir__(), *(k for k in extra if isinstance(k, str) and k.isidentifier())]

    def __repr__(self):
        parts = [f"{self.get('level', 'object')} {self.get('object_id', '?')}", f"{self.n_voxels} voxels"]
        if self.get("track_id") is not None:
            parts.append(f"track {self['track_id']}")
        if self.get("parent_object_id") is not None:
            parts.append(f"parent {self['parent_object_id']}")
        return "<" + " | ".join(parts) + ">"

    # identity --------------------------------------------------------------
    @property
    def id(self):
        return self.get("object_id")

    @property
    def parent_id(self):
        return self.get("parent_object_id")

    # geometry --------------------------------------------------------------
    @property
    def indices(self):
        """``indices_3d`` (z, y, x) for a 3D object, ``indices_2d`` (y, x) otherwise."""
        idx = self.get("indices_3d")
        if idx is None or not len(idx):
            idx = self.get("indices_2d")
        return np.empty((0, 2), dtype=np.int64) if idx is None else np.asarray(idx)

    @property
    def is_3d(self):
        idx = self.get("indices_3d")
        return idx is not None and len(idx) > 0

    @property
    def n_voxels(self):
        """Number of voxels (3D object) or pixels (2D object)."""
        return len(self.indices)

    @property
    def footprint(self):
        """(y, x) pixels covered by the object."""
        idx = self.get("indices_2d")
        if idx is not None and len(idx):
            return np.asarray(idx)
        idx = self.indices
        return np.unique(idx[:, -2:], axis=0) if len(idx) else np.empty((0, 2), dtype=np.int64)

    @property
    def voxel_index(self):
        """Index arrays in the full dataset grid: ``(z, y, x)`` (3D) or ``(y, x)`` (2D).

        ``ds["W"].values[obj.voxel_index]`` gives the same values as ``obj.W``.
        """
        if not self.is_3d:
            y, x = self.footprint.T
            return y, x
        z, y, x = self.indices.T
        z_index = None if self._source is None else self._source.z_index
        return (z if z_index is None else z_index[z]), y, x

    # values ----------------------------------------------------------------
    def field(self, name):
        """Values of dataset variable ``name`` on the object (see the class docstring)."""
        if self._source is None:
            raise KeyError(f"No dataset attached to {self.id}: cannot read '{name}'")
        arr = self._source.field(name)
        if arr.ndim == 3:
            if self.is_3d:
                values = arr[tuple(self.indices.T)]
            else:
                y, x = self.footprint.T
                values = arr[:, y, x]
        elif arr.ndim == 2:
            y, x = self.footprint.T
            values = arr[y, x]
        else:
            raise ValueError(
                f"'{name}' has {arr.ndim} dimensions; expected (level, y, x) or (y, x) "
                "(select one time first, e.g. ds.isel(time=i))"
            )
        return FieldValues(values, name=name)

    def stat(self, name, how="max"):
        """``field(name)`` reduced by ``how``: "max", "min", "mean", "median", "sum", "std", "p90" or a callable."""
        return reduce_values(self.field(name), how)

    # hierarchy -------------------------------------------------------------
    def descendants(self, level):
        """Every object of ``level`` below this one, at any depth."""
        out = ObjectList(name=level)
        for name, objs in self.children.items():
            if name == level:
                out.extend(objs)
            for child in objs:
                out.extend(child.descendants(level))
        return out


def _value_getter(spec):
    if callable(spec):
        return getattr(spec, "__name__", "value"), spec
    if isinstance(spec, tuple):
        name, how = spec
        return f"{name}_{how}", lambda obj: obj.stat(name, how)
    if isinstance(spec, str) and "." in spec:
        name, how = spec.rsplit(".", 1)
        if _is_reducer(how):
            return f"{name}_{how}", lambda obj: obj.stat(name, how)

    def getter(obj):
        try:
            return getattr(obj, spec)
        except AttributeError:
            return _MISSING

    return spec, getter


def _is_scalar(value):
    return value is None or np.isscalar(value)


class ObjectList(list):
    """The objects of one level (``list``), with selection and tabulation helpers.

    - ``objs[0]``, ``objs[-3:]``, ``objs["t0_core_0002"]`` (by ``object_id``);
    - ``objs.area_km2``: array of that key over the objects; ``objs.W``: list of arrays;
    - ``objs.stat("W", "max")``: one value per object;
    - ``objs.filter(lambda o: o.W.max() > 10)``, ``objs.filter(parent_object_id=...)``;
    - ``objs.sort_by("area_km2", reverse=True)``, ``objs.max_by("W")``;
    - ``objs.to_dataframe("parent_object_id", "n_voxels", "W.max", W_p90=("W", "p90"))``.
    """

    def __init__(self, objects=(), name=None):
        super().__init__(objects)
        self.name = name

    def __getitem__(self, key):
        if isinstance(key, str):
            for obj in self:
                if obj.get("object_id") == key:
                    return obj
            raise KeyError(f"No object '{key}' in {self.name or 'this list'}")
        out = super().__getitem__(key)
        return ObjectList(out, self.name) if isinstance(key, slice) else out

    def __getattr__(self, name):
        if name.startswith("_") or name == "name":
            raise AttributeError(name)
        values = [getattr(obj, name) for obj in self]
        return np.array(values) if all(_is_scalar(v) for v in values) else values

    def __repr__(self):
        return f"ObjectList({self.name or '?'}: {len(self)} objects)"

    @property
    def ids(self):
        return [obj.get("object_id") for obj in self]

    def get(self, object_id, default=None):
        try:
            return self[object_id]
        except KeyError:
            return default

    def filter(self, predicate=None, **equals):
        """Objects for which ``predicate(obj)`` is true and every ``key=value`` matches."""
        return ObjectList(
            (
                obj
                for obj in self
                if (predicate is None or predicate(obj)) and all(obj.get(k) == v for k, v in equals.items())
            ),
            self.name,
        )

    def sort_by(self, key, how="max", reverse=False):
        """Sorted by a key (``"area_km2"``), a variable reduced by ``how`` (``"W"``) or a callable."""
        return ObjectList(sorted(self, key=self._key(key, how), reverse=reverse), self.name)

    def max_by(self, key, how="max"):
        """The object with the largest key / reduced variable / callable value."""
        return max(self, key=self._key(key, how)) if self else None

    def min_by(self, key, how="min"):
        return min(self, key=self._key(key, how)) if self else None

    @staticmethod
    def _key(key, how):
        if callable(key):
            return key

        def value(obj):
            v = obj[key]
            return reduce_values(v, how) if isinstance(v, np.ndarray) else v

        return value

    def stat(self, name, how="max"):
        """``obj.stat(name, how)`` for every object, as an array."""
        return np.array([obj.stat(name, how) for obj in self], dtype=float)

    def _scalar_keys(self):
        keys = {}
        for obj in self:
            for k, v in obj.items():
                if k != "object_id" and _is_scalar(v):
                    keys.setdefault(k)
        return list(keys)

    def to_dataframe(self, *columns, **named):
        """One row per object, indexed by ``object_id``.

        Columns: any key or property (``"parent_object_id"``, ``"n_voxels"``),
        ``"W.max"`` / ``("W", "p90")`` for a reduced variable, or a callable.
        Keyword arguments name the column: ``W_max=("W", "max")``.
        Without columns: every scalar key, plus ``n_voxels``.
        """
        import pandas as pd

        if not columns and not named:
            columns = (*self._scalar_keys(), "n_voxels")
        specs = [_value_getter(c) for c in columns]
        specs += [(label, _value_getter(spec)[1]) for label, spec in named.items()]

        data = {}
        for label, getter in specs:
            values = [getter(obj) for obj in self]
            if self and all(v is _MISSING for v in values):
                raise KeyError(f"No object of {self.name or 'this list'} has a key or variable '{label}'")
            data[label] = [None if v is _MISSING else v for v in values]
        return pd.DataFrame(data, index=pd.Index(self.ids, name="object_id"))


class TimeStep(dict):
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        levels = dict.get(self, "levels") or {}
        if name in levels:
            return levels[name]
        if name in self:
            return self[name]
        raise AttributeError(f"No level or key '{name}' (levels: {list(levels)})")

    def __dir__(self):
        return [*super().__dir__(), *(dict.get(self, "levels") or {})]

    @property
    def objects(self):
        return ObjectList((obj for objs in self["levels"].values() for obj in objs), "all")

    def clear_cache(self):
        cache = self.__dict__.get("_field_cache")
        if cache is not None:
            cache.clear()

    def __repr__(self):
        counts = ", ".join(f"{k}: {len(v)}" for k, v in self["levels"].items())
        return f"<TimeStep {self.get('time')} | {counts}>"


class Results(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            for step in self:
                if step.get("time") == key:
                    return step
            raise KeyError(f"No timestep '{key}' (times: {self.times})")
        out = super().__getitem__(key)
        return Results(out) if isinstance(key, slice) else out

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if self and name in self[0]["levels"]:
            return self.level(name)
        raise AttributeError(f"No level '{name}' (levels: {self.level_names})")

    def __dir__(self):
        return [*super().__dir__(), *self.level_names]

    @property
    def times(self):
        return [step.get("time") for step in self]

    @property
    def level_names(self):
        return list(self[0]["levels"]) if self else []

    def level(self, name):
        """Objects of level ``name`` over every timestep."""
        return ObjectList((obj for step in self for obj in step["levels"][name]), name)

    def counts(self):
        """Number of objects per level (columns) and timestep (rows)."""
        import pandas as pd

        return pd.DataFrame(
            {name: [len(step["levels"][name]) for step in self] for name in self.level_names},
            index=pd.Index(self.times, name="time"),
        )

    def to_dataframe(self, level, *columns, **named):
        """``ObjectList.to_dataframe`` over every timestep of ``level``."""
        return self.level(level).to_dataframe(*columns, **named)

    def clear_cache(self):
        for step in self:
            step.clear_cache()

    def __repr__(self):
        return f"Results({len(self)} timesteps, levels: {self.level_names})"