# SQS configurational scatter of the elastic constants

A second, independent SQS cell of five alloys, computed with the dataset protocol
(PBEsol, 55/550 Ry, Gaussian smearing 0.009 Ry; QE 7.4.1 + thermo_pw 2.1.0,
`what='scf_elastic_constants'`, relaxed ions, strains of +/-0.25% and +/-0.75%,
`forc_conv_thr` 5e-4, `etot_conv_thr` 5e-6). Each cell was first vc-relaxed
until the total force was below 5e-4 Ry/bohr and |P| < 0.5 kbar.

- `inputs/Alloy_N_1.in`: vc-relax input of the new SQS cell.
- `inputs/Alloy_N_1*elastic.in`, `inputs/thermo_control`: thermo_pw input built
  from the relaxed geometry.
- `outputs/Alloy_N_sqs1.out.xz`: thermo_pw output (full 6x6 tensor);
  `outputs/Alloy_N_sqs1.relax.out.xz`: vc-relax output.
- `sqs_realizations.csv`: cubic C11, C12, C44, B, C' (GPa) of the dataset cell
  and the new cell. Alloy_95 and Alloy_96 are given as values only (their raw
  outputs were not kept). P0_kbar is the unstrained-cell pressure of the new run.
- `pooled_scatter.csv`: standard deviation pooled over the five pairs
  (5 degrees of freedom), with chi-squared 95% confidence intervals.

Reproduce the per-alloy table:

    xz -dk data/sqs_scatter/outputs/Alloy_*_sqs1.out.xz
    python layer2/sqs_scatter.py data/sqs_scatter/outputs/Alloy_{26,98,150}_sqs1.out
