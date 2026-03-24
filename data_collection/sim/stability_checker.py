"""Physics-based stability checker for box removal safety evaluation."""

import numpy as np


class StabilityChecker:
    """
    Determines whether removing a box causes the remaining stack to collapse.

    Works by comparing box positions before and after removal.  A displacement
    exceeding `threshold` meters marks a box as "moved", making the removal
    unsafe (unstable).
    """

    def __init__(self, threshold: float = 0.02, velocity_threshold: float = 0.005):
        self.threshold = threshold
        self.velocity_threshold = velocity_threshold
        self.positions_before = {}
        self._last_positions = {}
        self._stable_frames = 0

    def snapshot_positions(self, box_gen):
        """Record a position snapshot for all boxes (call before removal)."""
        self.positions_before = box_gen.get_all_box_positions()

    def reset_convergence(self):
        """Reset the dynamic convergence detector."""
        self._last_positions = {}
        self._stable_frames = 0

    def check_converged(
        self,
        box_gen,
        min_stable_frames: int = 10,
        max_frames: int = 120,
        excluded_path: str = None,
    ) -> bool:
        """
        Check whether all boxes have settled (velocity ≈ 0).

        Returns True when the maximum inter-frame displacement stays below
        `velocity_threshold` for `min_stable_frames` consecutive frames.
        """
        exclude_paths = [excluded_path] if excluded_path else []
        current_positions = box_gen.get_all_box_positions(exclude_paths=exclude_paths)

        if not self._last_positions:
            self._last_positions = current_positions
            self._stable_frames = 0
            return False

        max_velocity = 0.0
        for path, pos in current_positions.items():
            if path in self._last_positions:
                velocity = np.linalg.norm(pos - self._last_positions[path])
                max_velocity = max(max_velocity, velocity)

        self._last_positions = current_positions

        if max_velocity < self.velocity_threshold:
            self._stable_frames += 1
        else:
            self._stable_frames = 0

        return self._stable_frames >= min_stable_frames

    def check(self, box_gen, removed_path: str) -> dict:
        """
        Evaluate stability after a box has been removed.

        Returns a dict with `is_stable`, `stability_label` (1=safe, 0=unsafe),
        `moved_boxes` list, and `total_boxes` count.
        """
        positions_after = box_gen.get_all_box_positions(
            exclude_paths=[removed_path]
        )

        moved_boxes = []
        for path, pos_before in self.positions_before.items():
            if path == removed_path or path not in positions_after:
                continue

            pos_after = positions_after[path]
            displacement = np.linalg.norm(pos_after - pos_before)

            if displacement > self.threshold:
                moved_boxes.append({
                    "path": path,
                    "name": path.split("/")[-1],
                    "displacement": float(displacement),
                    "pos_before": pos_before.tolist(),
                    "pos_after": pos_after.tolist(),
                })

        is_stable = len(moved_boxes) == 0
        return {
            "is_stable": is_stable,
            "stability_label": 1 if is_stable else 0,
            "moved_boxes": moved_boxes,
            "total_boxes": len(positions_after),
        }
