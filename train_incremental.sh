# Change the path here ===================================================
# path to the dataset, no / at the end
dataset_path=GVFi_datasets
# ========================================================================
output=output/increment
for exp in pen1 #hammer pen2 # pen1 box mat 
do
  python incremental_train_v3.py -s $dataset_path/$exp -m $output/$exp --skip_warmup --eval --is_blender --incremental_warmup_time 0.25 --incremental_max_time 0.9 --incremental_warmup_iterations 10000 --deform_max_time 0.2
  python metrics_plot.py
  # python render.py -m $output/$exp --mode render 
  # python metrics.py -m $output/$exp --s test
  # python metrics.py -m $output/$exp --s val
done