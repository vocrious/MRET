# MRET

Code for **MRET: Motion Rhythm-Aware Event Transformer for Event-Based Action Recognition**.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Data and training

Prepare one `.npz` file per action segment with `events` (timestamp-ordered integer columns `x, y, t, p`, time in microseconds, polarity 0 or 1) and `sensor_hw` (`[height, width]`). Provide `train.csv` and `val.csv` with columns `file,label`, using relative file paths and zero-based labels. `test.csv` is optional.

```bash
python train.py dvs128 --root data/dvs128 --output runs/dvs128
```

Run `python train.py --help` for the available dataset profiles and options. Pretrained weights are not included.

## Citation

Zhonggui Sun and Yawen Zhang. *MRET: Motion Rhythm-Aware Event Transformer for Event-Based Action Recognition*.

The architecture follows [Event Transformer](https://github.com/AlbertoSabater/EventTransformer).
