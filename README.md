# Artemis 2 Trajectory Simulation

This workspace contains a VPython-based Artemis II trajectory animation plus a combined visual and analysis runner.

## Files

- `trajectory.py`: the original animation script.
- `trajectory_analysis.py`: combined visual and analysis mode with live plots and metrics.

## Requirements

- Python 3.11+
- `vpython`
- `numpy`

## Usage

Run the original animation:

```bash
python3 trajectory.py
```

Run the combined visual + analysis mode:

```bash
python3 trajectory_analysis.py --visual
```

Optional flags:

```bash
python3 trajectory_analysis.py --visual --include-sun
python3 trajectory_analysis.py --visual --dt 5
python3 trajectory_analysis.py --visual --realtime-steps 10
```

Run the numeric analysis only:

```bash
python3 trajectory_analysis.py
```

## Notes

- The original trajectory logic is kept aligned with `trajectory.py`.
- Visual mode uses a fullscreen-style layout with graphs on the left and the 3D scene on the right.
