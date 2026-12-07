"""Shared settings. Same model as the public baseline repo (kelvin + log blend of histogram GBMs); no data in this bundle."""
import os
FEATURES = ["x_H", "log_P", "mean_mass_nonH", "mean_en_nonH", "frac_d_block", "src_superhydra", "vol_per_atom", "density_gcc",
            "d_HH_min", "d_XH_min", "nH_within_1p3", "nH_within_2p0", "deg_mean_1p6", "deg_std_2p0", "dim_1p6",
            "largest_comp_frac_1p6", "H2_dimer_frac", "cage_H_frac", "nX_near_H", "n_distinct_H_sites", "N_EF_total_per_atom",
            "N_EF_H_per_atom", "N_EF_nonH_per_atom", "H_frac_EF", "dHH_nn_mean", "dHH_nn_cv", "log_NEF_per_vol", "H_DOS_frac",
            "phi_star", "phi"]
PARAMS = dict(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0)
N_SEEDS = 5
FLOOR_K = 0.1


def seeds():
    base = int(os.environ["QEI_FOLD_SEED"])
    return [base * 100 + k for k in range(N_SEEDS)]   # every random source derives from QEI_FOLD_SEED
