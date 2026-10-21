"""Browser-independent checks for frontend values and histogram drill-through boundaries."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest


def test_dashboard_matches_histogram_boundaries_and_missing_values():
    if not shutil.which("node"):
        pytest.skip("Node.js unavailable")
    module = Path(__file__).resolve().parents[1] / "src/ego_pipeline/hand_qc/static/dashboard.js"
    script = """
      import {histogramRange, curveValue, curveTimestamp} from MODULE;
      const first = histogramRange([0, 1, 2], 0), last = histogramRange([0, 1, 2], 1);
      const negative = histogramRange([-1, 0, 1], 0);
      const f = {geometry: {distances: {camera_left: 0.75}, camera: {speed: 4},
        raw: {distances: {camera_left: 0.5}}}};
      if (!(first.max_value < 1 && first.max_value >= 1 - Number.EPSILON)) throw Error('bucket overlap');
      if (last.max_value !== 2 || last.min_value !== 1 || negative.max_value >= 0) throw Error('bucket end');
      if (curveValue(f, 'camera_left') !== .75 || curveValue(f, 'camera_left', 'raw') !== .5) throw Error('variant mix');
      if (curveValue({}, 'camera_left') !== null || curveValue(f, 'right_speed') !== null) throw Error('missing filled');
      if (curveValue(f, 'camera_speed') !== 4) throw Error('camera motion lost');
      const rect = {left: 10, width: 450};
      if (curveTimestamp(30, rect, 20, 26) !== 20) throw Error('plot margin changed timestamp');
      if (curveTimestamp(242, rect, 20, 26) !== 23) throw Error('plot midpoint changed timestamp');
    """.replace("MODULE", json.dumps(module.as_uri()))
    subprocess.run(["node", "--input-type=module", "-e", script], check=True, capture_output=True, text=True)
