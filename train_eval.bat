@echo off
REM Change the path here ===================================================
REM path to the dataset, no \ at the end
set dataset_path=GVFi_datasets
REM ========================================================================
set output=output\GoPro

for %%exp in (pen1 box mat collision cube hammer pen2) do (
  python train.py -s %%exp -m %dataset_path%\%output%\%%exp --eval --is_blender --max_time 0.75
  python render.py -m %output%\%%exp --mode render --skip_train
  python metrics.py -m %output%\%%exp --s test
  python metrics.py -m %output%\%%exp --s val
)