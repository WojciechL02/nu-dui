#!/bin/bash

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1

nruns=5
results_dir=./results
data_dir=./data


for target in var_30 var_24 rar_xxl rar_xl; do
  for run_type in real synth ae_synth; do
    for ss_len in 100 500 1000 2000; do
      for method in lbe tice threshold alphamax; do
        for p in $(seq 0.1 0.1 1.0); do
          python main.py target=$target prob=$p run_type=$run_type n_runs=$nruns method=$method data_dir=$data_dir results_dir=$results_dir/main ss_len=$ss_len &
        done
        wait
      done
    done
  done
done

for target in dit_rf; do
  for run_type in real synth ae_synth; do
    for ss_len in 100 500 1000 2000; do
      for method in lbe_dit tice threshold alphamax; do
        for p in $(seq 0.1 0.1 1.0); do
          python main.py target=$target prob=$p run_type=$run_type n_runs=$nruns method=$method data_dir=$data_dir results_dir=$results_dir/main ss_len=$ss_len &
        done
        wait
      done
    done
  done
done

for target in var_36; do
  for run_type in real synth ae_synth; do
    for ss_len in 100 500 1000 2000; do
      for method in tice threshold alphamax; do
        for p in $(seq 0.1 0.1 1.0); do
          python main.py target=$target prob=$p run_type=$run_type n_runs=$nruns method=$method data_dir=$data_dir results_dir=$results_dir/main ss_len=$ss_len &
        done
        wait
      done
    done
  done
done

for target in var_36; do
  for run_type in real synth ae_synth; do
    for ss_len in 100 500 1000 2000; do
      for method in lbe; do
        for p in $(seq 0.1 0.1 1.0); do
          python main.py target=$target prob=$p run_type=$run_type n_runs=$nruns method=$method method.pul_args.pretraining_epochs=250 method.pul_args.pretraining_lr=1e-4 data_dir=$data_dir results_dir=$results_dir/main ss_len=$ss_len &
        done
        wait
      done
    done
  done
done

for target in var_30 var_24 rar_xxl rar_xl; do
  for run_type in real synth ae_synth; do
    for ss_len in 100 500 1000 2000; do
      for method in lbe; do
        for p in $(seq 0.05 0.05 0.5); do
          python main.py target=$target prob=$p run_type=$run_type n_runs=$nruns method=$method data_dir=$data_dir results_dir=$results_dir/low_p ss_len=$ss_len &
        done
        wait
      done
    done
  done
done

for target in var_36; do
  for run_type in real synth ae_synth; do
    for ss_len in 100 500 1000 2000; do
      for method in lbe; do
        for p in $(seq 0.05 0.05 0.5); do
          python main.py target=$target prob=$p run_type=$run_type n_runs=$nruns method=$method method.pul_args.pretraining_epochs=250 method.pul_args.pretraining_lr=1e-4 data_dir=$data_dir results_dir=$results_dir/low_p ss_len=$ss_len &
        done
        wait
      done
    done
  done
done

for target in dit_rf; do
  for run_type in real synth ae_synth; do
    for ss_len in 100 500 1000 2000; do
      for method in lbe_dit; do
        for p in $(seq 0.05 0.05 0.5); do
          python main.py target=$target prob=$p run_type=$run_type n_runs=$nruns method=$method method.pul_args.pretraining_epochs=250 method.pul_args.pretraining_lr=1e-4 data_dir=$data_dir results_dir=$results_dir/low_p ss_len=$ss_len &
        done
        wait
      done
    done
  done
done

# Experiments from the main paper
python analysis/create_sslen_table.py $results/main $results/main/plots
python analysis/create_plots.py $results/main --ss_len 2000
python analysis/low_p_mae_table.py
python analysis/ablation_distributional_equivalence.py --data_dir ./data

# Experiments from the Appendix
python analysis/ablation_ae.py $results/main --data_dir ./data
python analysis/create_table.py $results/main --ss_len 2000
