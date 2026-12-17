from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

from .detection import vertical_selection
from .level import DetectionContext, TrackingLevel
from .objects import DetectedObject, FieldSource, Levels, ObjectList, Results, TimeStep
from .trackers import _prune_links

def _detect_level(level, context, parents):
    objects = []
    for parent in parents:
        for item in level.detect(context=context, parent_object=parent):
            obj = dict(item)
            obj.setdefault("level", level.name)
            obj.setdefault("object_id", f"t{context.time_value}_{level.name}_{len(objects) + 1:04d}")
            obj.setdefault("time_value", context.time_value)
            if parent is not None:
                obj.setdefault("parent_object_id", parent.get("object_id"))
            objects.append(obj)
    return objects


def _detect_step(levels, dataset, time_index, time_value, timestamp_s, metadata):
    """Detect every level of one timestep, parents first. Pure: no tracker is touched."""
    context = DetectionContext(
        dataset=dataset,
        time_index=time_index,
        time_value=time_value,
        timestamp_s=timestamp_s,
        metadata=dict(metadata or {}),
    )
    level_results = {}
    for level in levels:
        parents = [None] if level.parent_name is None else level_results.get(level.parent_name, [])
        level_results[level.name] = _detect_level(level, context, parents)
    return {"time_index": time_index, "time": time_value, "timestamp_s": timestamp_s, "levels": level_results}


def _vertical_selection(dataset, params):
    try:
        return vertical_selection(dataset, params or {})
    except (AttributeError, TypeError, KeyError):  # not an xarray dataset, or custom params
        return (params or {}).get("vertical_dim", "level"), None


class HierarchicalTrackingEngine:
    """Runs N hierarchical detection levels, then tracks each level in chronological order."""

    def __init__(self, levels: List[TrackingLevel]):
        self.levels = levels
        self._validate_levels()
        self._child_levels = {
            level.name: [child.name for child in levels if child.parent_name == level.name] for level in levels
        }
        self.results_by_time = Results()

    def _validate_levels(self):
        names = {level.name for level in self.levels}
        seen = set()
        for level in self.levels:
            if level.name in seen:
                raise ValueError(f"Duplicate level name: {level.name}")
            parent = level.parent_name
            if parent is not None and parent not in names:
                raise ValueError(f"Level '{level.name}' references unknown parent '{parent}'")
            if parent is not None and parent not in seen:
                raise ValueError(f"Parent '{parent}' must appear before child '{level.name}'")
            seen.add(level.name)

    def reset(self):
        """Forget previous results and tracker states."""
        self.results_by_time = Results()
        for level in self.levels:
            reset = getattr(level.tracker, "reset", None)
            if callable(reset):
                reset()

    def _wrap(self, step, dataset):
        """Turn the detector dicts of one step into DetectedObject / ObjectList / TimeStep, linked parent <-> children."""
        cache = {}
        by_level = {}
        levels = Levels()
        for level in self.levels:
            dim, z_index = _vertical_selection(dataset, level.params)
            source = FieldSource(dataset, dim, z_index, cache)
            parents = by_level.get(level.parent_name, {})
            objects = ObjectList(name=level.name)
            index = {}
            for raw in step["levels"].get(level.name, []):
                obj = DetectedObject(raw, source=source, child_levels=self._child_levels[level.name])
                parent = parents.get(obj.get("parent_object_id"))
                if parent is not None:
                    obj.parent = parent
                    parent.children[level.name].append(obj)
                index[obj.get("object_id")] = obj
                objects.append(obj)
            by_level[level.name] = index
            levels[level.name] = objects
        wrapped = TimeStep({**step, "levels": levels})
        wrapped._field_cache = cache
        return wrapped

    def detect_time_step(self, dataset, time_index: int, time_value=None, timestamp_s=None, metadata=None):
        label = str(time_index if time_value is None else time_value)
        step = _detect_step(self.levels, dataset, time_index, label, timestamp_s, metadata)
        return self._wrap(step, dataset)

    def _track(self, step):
        for level in self.levels:
            level.track(step["time_index"], step["time"], step["timestamp_s"], step["levels"][level.name])
        self.results_by_time.append(step)

    def run_time_step(self, dataset, time_index: int, time_value=None, timestamp_s=None, metadata=None):
        """Detect and track one timestep; call it in chronological order."""
        step = self.detect_time_step(dataset, time_index, time_value, timestamp_s, metadata)
        self._track(step)
        return step

    def run(
        self,
        datasets: Sequence[Any],
        time_values: Optional[Sequence[Any]] = None,
        timestamps_s: Optional[Sequence[float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        n_workers: int = 1,
        executor: str = "thread",
        reset: bool = True,
    ):
        """Detect all timesteps (optionally in parallel), then track them in order.

        Returns :class:`Results` (a list of :class:`TimeStep`).
        ``executor="process"`` requires picklable datasets, detectors and rules.
        """
        if reset:
            self.reset()
        values = list(time_values) if time_values is not None else []
        stamps = list(timestamps_s) if timestamps_s is not None else []
        jobs = [
            (
                idx,
                str(values[idx]) if idx < len(values) else str(idx),
                stamps[idx] if idx < len(stamps) else None,
            )
            for idx in range(len(datasets))
        ]

        n_workers = min(max(1, int(n_workers)), len(jobs) or 1, os.cpu_count() or 1)
        if n_workers == 1:
            steps = [_detect_step(self.levels, datasets[i], i, label, ts, metadata) for i, label, ts in jobs]
        else:
            if executor == "process":
                pool_cls, levels = ProcessPoolExecutor, [replace(level, tracker=None) for level in self.levels]
            elif executor == "thread":
                pool_cls, levels = ThreadPoolExecutor, self.levels
            else:
                raise ValueError("executor must be 'thread' or 'process'")
            with pool_cls(max_workers=n_workers) as pool:
                futures = [pool.submit(_detect_step, levels, datasets[i], i, label, ts, metadata) for i, label, ts in jobs]
                steps = [f.result() for f in futures]

        for (i, _, _), step in zip(jobs, steps):
            self._track(self._wrap(step, datasets[i]))
        return self.results_by_time

     def finalize_tracks(self):
        out = {level.name: level.finalize_tracks() for level in self.levels}
        self._drop_rejected(out)
        for name, tracks in out.items():
            for track in tracks.values():
                history = track.get("history") if isinstance(track, dict) else None
                if isinstance(history, list) and not isinstance(history, ObjectList):
                    track["history"] = ObjectList(history, name)
        return out

    def _drop_rejected(self, out):
        """Remove from the results the objects of the tracks rejected by a track filter, with their
        descendants (a child always has a parent), and cut the removed objects out of the tracks."""
        kept = {}
        for level in self.levels:
            if getattr(level.tracker, "track_filter", False):
                kept[level.name] = {
                    i for track in out[level.name].values() for obj in track["history"]
                    for i in (obj.get("object_id"), *obj.get("object_id_extra", ()))
                }
        if not kept:
            return
        removed, stamps = set(), {}
        for step in self.results_by_time:
            stamps[step["time"]] = step["timestamp_s"]
            alive = set()
            for level in self.levels:
                objects = step["levels"][level.name]
                keep = [o for o in objects
                        if (level.name not in kept or o.get("object_id") in kept[level.name])
                        and (level.parent_name is None or o.get("parent_object_id") in alive)]
                if len(keep) < len(objects):
                    ids = {id(o) for o in keep}
                    removed.update(o.get("object_id") for o in objects if id(o) not in ids)
                    objects[:] = keep
                alive.update(o.get("object_id") for o in keep)
            for objects in step["levels"].values():  # links parent -> children of the wrapped objects
                for obj in objects:
                    for children in getattr(obj, "children", {}).values():
                        children[:] = [c for c in children if c.get("object_id") in alive]
        for level in self.levels:
            if level.name in kept:
                continue
            tracks = out[level.name]
            for tid in list(tracks):
                track = tracks[tid]
                history = [h for h in track["history"] if h.get("object_id") not in removed]
                if len(history) == len(track["history"]):
                    continue
                if not history:
                    del tracks[tid]
                    continue
                track["history"] = history
                track["start_time"], track["end_time"] = history[0].get("time_value"), history[-1].get("time_value")
                if "start_timestamp_s" in track:
                    track["start_timestamp_s"] = stamps.get(track["start_time"])
                    track["end_timestamp_s"] = stamps.get(track["end_time"])
                    track["duration_minutes"] = (track["end_timestamp_s"] - track["start_timestamp_s"]) / 60.0
            _prune_links(tracks)

    def run_and_track(
        self,
        datasets: Sequence[Any],
        time_values: Optional[Sequence[Any]] = None,
        timestamps_s: Optional[Sequence[float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        n_workers: int = 1,
        executor: str = "thread",
    ):
        self.run(datasets, time_values, timestamps_s, metadata, n_workers=n_workers, executor=executor)
        return {"results_by_time": self.results_by_time, "tracks_by_level": self.finalize_tracks()}
