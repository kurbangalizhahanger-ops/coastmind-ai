# CoastMind AI - result tables (auto-generated)

## Verification (scripts/validate_model.py)

| test | quantity | value | criterion | result |
|---|---|---|---|---|
| V1 lake at rest | max |U| after 1800 s [m/s] | 3.253e-15 | < 1e-10 | PASS |
| V2 closed-basin mass | relative volume change [-] | 0 | < 1e-12 | PASS |
| V3 dam break (Ritter) | L1 depth error, 50 cells [m] | 0.0211 | decreasing with refinement | PASS |
| V3 dam break (Ritter) | L1 depth error, 100 cells [m] | 0.01568 | decreasing with refinement | PASS |
| V3 dam break (Ritter) | L1 depth error, 200 cells [m] | 0.01072 | decreasing with refinement | PASS |
| V3 dam break (Ritter) | L1 depth error, 400 cells [m] | 0.006854 | decreasing with refinement | PASS |
| V3 dam break (Ritter) | observed order (200->400 cells) | 0.6457 | > 0.5 (first-order scheme) | PASS |
| V4 wind set-up | surface slope numerical / analytical [-] | 0.9979 | within 5 % | PASS |
| V5 uniform flow (Manning) | mid-channel depth / normal depth [-] | 1.009 | within 5 % | PASS |
| V6 Exner closed domain | sum of bed change after 100 steps [m] | 1.396e-16 | < 1e-9 | PASS |

## Experiment scenarios (5 morphological days, MORFAC 20)

| scenario_id | mean_speed_ms | max_speed_ms | max_tau_max_pa | deposition_volume_nav_m3 | erosion_volume_nav_m3 | max_deposition_m | max_erosion_m | min_charted_depth_nav_final_m | deficit_volume_final_m3 | water_mass_error_m3 | sediment_mass_error_m3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | 0.02693 | 0.06303 | 1.251 | 0 | 0 | 8.768e-05 | 0.0001033 | 11 | 0 | -1.024e-08 | -1.11e-16 |
| S2 | 0.1478 | 0.3784 | 2.118 | 0 | 0 | 0.02514 | 0.01848 | 11 | 0 | 1.024e-08 | 2.046e-12 |
| S3 | 0.3068 | 0.7584 | 3.012 | 1.248e+04 | 1439 | 0.3934 | 0.1186 | 10.81 | 0 | -1.723e-08 | -5.53e-10 |
| S4 | 0.5446 | 1.269 | 3.083 | 1.014e+05 | 6064 | 1.567 | 1.006 | 9.433 | 3.82e+04 | 1.583e-08 | -1.164e-09 |
| S5 | 0.3171 | 0.759 | 4.366 | 2.195e+05 | 7005 | 3.537 | 2.935 | 8.12 | 1.333e+05 | -3.166e-08 | 1.513e-09 |
| S6 | 0.3872 | 1.141 | 4.509 | 2.208e+05 | 6516 | 3.658 | 1.589 | 8.438 | 1.312e+05 | -1.723e-08 | 1.164e-09 |

## Held-out model metrics - test (all horizons pooled)

| region | model | n | mae | rmse | r2 | bias | skill_vs_persistence | runtime_ms_per_1000 |
|---|---|---|---|---|---|---|---|---|
| all | persistence | 598542 | 0.01828 | 0.06073 | -0.02149 | -0.00881 | 0 | 0.02611 |
| navigation | persistence | 80388 | 0.0171 | 0.08891 | -0.03333 | -0.01597 | 0 | 0.02611 |
| all | exner_extrapolation | 598542 | 0.002428 | 0.01602 | 0.9289 | 0.0002025 | 0.7362 | 0.02827 |
| navigation | exner_extrapolation | 80388 | 0.001374 | 0.0101 | 0.9867 | -0.00114 | 0.8864 | 0.02827 |
| all | ridge | 598542 | 0.009514 | 0.03233 | 0.7105 | -0.0002463 | 0.4676 | 0.1389 |
| navigation | ridge | 80388 | 0.009563 | 0.04578 | 0.7261 | -0.0005616 | 0.4851 | 0.1389 |
| all | random_forest | 598542 | 0.002893 | 0.01816 | 0.9087 | -0.0001636 | 0.701 | 2.845 |
| navigation | random_forest | 80388 | 0.001733 | 0.01285 | 0.9784 | -0.000825 | 0.8554 | 2.845 |
| all | xgboost | 598542 | 0.004443 | 0.03172 | 0.7213 | -0.001236 | 0.4777 | 0.5304 |
| navigation | xgboost | 80388 | 0.005552 | 0.05206 | 0.6457 | -0.004624 | 0.4145 | 0.5304 |
| all | hybrid_random_forest | 598542 | 0.00225 | 0.01473 | 0.94 | -4.809e-05 | 0.7575 | 2.22 |
| navigation | hybrid_random_forest | 80388 | 0.0007818 | 0.006115 | 0.9951 | -0.0002962 | 0.9312 | 2.22 |
| all | hybrid_xgboost | 598542 | 0.002564 | 0.01494 | 0.9382 | -0.0005095 | 0.754 | 0.539 |
| navigation | hybrid_xgboost | 80388 | 0.001215 | 0.009661 | 0.9878 | -0.0008356 | 0.8913 | 0.539 |

## Held-out model metrics - ood_test (all horizons pooled)

| region | model | n | mae | rmse | r2 | bias | skill_vs_persistence | runtime_ms_per_1000 |
|---|---|---|---|---|---|---|---|---|
| all | persistence | 687077 | 0.03053 | 0.08101 | -0.07445 | -0.02133 | 0 | 0.01834 |
| navigation | persistence | 91872 | 0.02938 | 0.128 | -0.0502 | -0.02798 | 0 | 0.01834 |
| all | exner_extrapolation | 687077 | 0.004028 | 0.02105 | 0.9275 | 0.0003381 | 0.7402 | 0.02039 |
| navigation | exner_extrapolation | 91872 | 0.00318 | 0.01839 | 0.9783 | -0.001918 | 0.8563 | 0.02039 |
| all | ridge | 687077 | 0.01489 | 0.04248 | 0.7045 | -0.0004495 | 0.4756 | 0.09537 |
| navigation | ridge | 91872 | 0.01536 | 0.0653 | 0.7267 | -0.0006167 | 0.4898 | 0.09537 |
| all | random_forest | 687077 | 0.005529 | 0.02541 | 0.8943 | 3.928e-05 | 0.6863 | 2.702 |
| navigation | random_forest | 91872 | 0.004652 | 0.02995 | 0.9425 | -0.002748 | 0.766 | 2.702 |
| all | xgboost | 687077 | 0.008315 | 0.04476 | 0.6721 | -0.002196 | 0.4475 | 0.5261 |
| navigation | xgboost | 91872 | 0.01184 | 0.0853 | 0.5335 | -0.01038 | 0.3335 | 0.5261 |
| all | hybrid_random_forest | 687077 | 0.004138 | 0.02042 | 0.9318 | 0.0001307 | 0.748 | 2.247 |
| navigation | hybrid_random_forest | 91872 | 0.002618 | 0.01629 | 0.983 | -0.0009392 | 0.8727 | 2.247 |
| all | hybrid_xgboost | 687077 | 0.005703 | 0.02194 | 0.9212 | -0.002346 | 0.7292 | 0.532 |
| navigation | hybrid_xgboost | 91872 | 0.002728 | 0.01674 | 0.982 | -0.001336 | 0.8692 | 0.532 |

## Test RMSE [m] by horizon, navigation cells

| model | 1 | 2 | 4 |
|---|---|---|---|
| exner_extrapolation | 0.001066 | 0.004531 | 0.0185 |
| hybrid_random_forest | 0.0009161 | 0.003044 | 0.01108 |
| hybrid_xgboost | 0.002675 | 0.00548 | 0.01706 |
| persistence | 0.03601 | 0.07183 | 0.1429 |
| random_forest | 0.003296 | 0.009553 | 0.02168 |
| ridge | 0.04129 | 0.004383 | 0.07231 |
| xgboost | 0.02215 | 0.04182 | 0.08345 |

## LSTM comparison (horizon m = 1, identical sequence rows)

| split | region | model | rmse | r2 |
|---|---|---|---|---|
| test | all | lstm | 0.00507 | 0.9616 |
| test | navigation | lstm | 0.0019 | 0.9975 |
| test | all | persistence | 0.02617 | -0.02353 |
| test | navigation | persistence | 0.03878 | -0.04384 |
| test | all | exner_extrapolation | 0.003184 | 0.9848 |
| test | navigation | exner_extrapolation | 0.001107 | 0.9991 |
| test | all | random_forest | 0.006865 | 0.9296 |
| test | navigation | random_forest | 0.003361 | 0.9922 |
| test | all | xgboost | 0.01415 | 0.7008 |
| test | navigation | xgboost | 0.02453 | 0.5825 |
| test | all | hybrid_random_forest | 0.004645 | 0.9677 |
| test | navigation | hybrid_random_forest | 0.0009285 | 0.9994 |
| test | all | hybrid_xgboost | 0.005416 | 0.9562 |
| test | navigation | hybrid_xgboost | 0.002674 | 0.995 |
| ood_test | all | lstm | 0.006453 | 0.9618 |
| ood_test | navigation | lstm | 0.003025 | 0.9967 |
| ood_test | all | persistence | 0.03439 | -0.08565 |
| ood_test | navigation | persistence | 0.05465 | -0.0681 |
| ood_test | all | exner_extrapolation | 0.004528 | 0.9812 |
| ood_test | navigation | exner_extrapolation | 0.002571 | 0.9976 |
| ood_test | all | random_forest | 0.009586 | 0.9157 |
| ood_test | navigation | random_forest | 0.00796 | 0.9773 |
| ood_test | all | xgboost | 0.02069 | 0.6071 |
| ood_test | navigation | xgboost | 0.0353 | 0.5543 |
| ood_test | all | hybrid_random_forest | 0.005948 | 0.9675 |
| ood_test | navigation | hybrid_random_forest | 0.002279 | 0.9981 |
| ood_test | all | hybrid_xgboost | 0.007694 | 0.9457 |
| ood_test | navigation | hybrid_xgboost | 0.002625 | 0.9975 |

## Hyper-parameter sensitivity (validation scenarios)

| model | max_depth | rmse | r2 |
|---|---|---|---|
| random_forest | 6 | 0.006739 | 0.8018 |
| random_forest | 10 | 0.004195 | 0.9232 |
| random_forest | 14 | 0.003561 | 0.9446 |
| random_forest | 18 | 0.003483 | 0.9471 |
| random_forest | 24 | 0.003423 | 0.9489 |
| xgboost | 4 | 0.003425 | 0.9488 |
| xgboost | 6 | 0.003165 | 0.9563 |
| xgboost | 8 | 0.00304 | 0.9597 |
| xgboost | 10 | 0.003008 | 0.9605 |

## Feature importance

| feature | rf_impurity | rf_permutation_val | xgb_gain |
|---|---|---|---|
| dz_prev | 0.516 | 1.669 | 0.09741 |
| dt_morph | 0.1901 | 0.449 | 0.1081 |
| u_orbital | 0.008743 | 0.02294 | 0.006673 |
| qy | 0.02804 | 0.02246 | 0.0178 |
| div_q | 0.1864 | 0.02182 | 0.33 |
| h | 0.00372 | 0.01174 | 0.0065 |
| v | 0.009091 | 0.006426 | 0.01598 |
| theta_max | 0.004535 | 0.006413 | 0.007869 |
| z_b | 0.003507 | 0.005249 | 0.009122 |
| slope_y | 0.0068 | 0.004429 | 0.01266 |

## Experiment scenarios: navigation-area RMSE [m] (t4 -> t8)

| scenario_id | exner_extrapolation | hybrid_random_forest | hybrid_xgboost | persistence | random_forest | xgboost |
|---|---|---|---|---|---|---|
| S1 | 0 | 3.4e-06 | 1.096e-05 | 0 | 5.905e-06 | 1.14e-05 |
| S2 | 0 | 8.849e-07 | 1.134e-05 | 0 | 7.082e-06 | 1.18e-05 |
| S3 | 0.0003587 | 0.0001759 | 0.0001322 | 0.0133 | 0.0004442 | 0.0003928 |
| S4 | 0.008723 | 0.0069 | 0.006516 | 0.1088 | 0.01513 | 0.0314 |
| S5 | 0.02197 | 0.01169 | 0.01591 | 0.2018 | 0.0326 | 0.08767 |
| S6 | 0.05235 | 0.03642 | 0.03948 | 0.3904 | 0.06013 | 0.2678 |

## Dredging strategies per scenario

| scenario_id | strategy | planned_volume_m3 | remaining_shortfall_volume_m3 | compliance_fraction | planned_cost_hcu | reactive_cost_hcu | total_cost_hcu | constraints_ok |
|---|---|---|---|---|---|---|---|---|
| S3 | no_predictive_maintenance | 0 | 0 | 1 | 0 | 0 | 0 | True |
| S3 | threshold | 0 | 0 | 1 | 0 | 0 | 0 | True |
| S3 | ai_lp_hybrid_random_forest | 0 | 0 | 1 | 0 | 0 | 0 | True |
| S3 | ai_lp_random_forest | 0 | 0 | 1 | 0 | 0 | 0 | True |
| S3 | ai_lp_xgboost | 0 | 0 | 1 | 0 | 0 | 0 | True |
| S3 | oracle_lp | 0 | 0 | 1 | 0 | 0 | 0 | True |
| S4 | no_predictive_maintenance | 0 | 1.505e+04 | 0.9444 | 0 | 3.209e+05 | 3.209e+05 | True |
| S4 | threshold | 1.851e+04 | 3227 | 0.9773 | 2.721e+05 | 1.081e+05 | 6.407e+05 | True |
| S4 | ai_lp_hybrid_random_forest | 1.259e+04 | 2896 | 0.9646 | 2.011e+05 | 1.021e+05 | 5.005e+05 | True |
| S4 | ai_lp_random_forest | 1.078e+04 | 4504 | 0.952 | 1.793e+05 | 1.311e+05 | 4.773e+05 | True |
| S4 | ai_lp_xgboost | 7940 | 7173 | 0.9495 | 1.453e+05 | 1.791e+05 | 4.48e+05 | True |
| S4 | oracle_lp | 1.242e+04 | 2627 | 0.9924 | 1.991e+05 | 9.729e+04 | 4.92e+05 | True |
| S5 | no_predictive_maintenance | 0 | 5.557e+04 | 0.8914 | 0 | 1.05e+06 | 1.05e+06 | True |
| S5 | threshold | 4.376e+04 | 2.014e+04 | 0.9419 | 5.751e+05 | 4.124e+05 | 1.426e+06 | True |
| S5 | ai_lp_hybrid_random_forest | 4.512e+04 | 1.071e+04 | 0.9167 | 5.914e+05 | 2.427e+05 | 1.275e+06 | True |
| S5 | ai_lp_random_forest | 3.996e+04 | 1.569e+04 | 0.899 | 5.296e+05 | 3.323e+05 | 1.249e+06 | True |
| S5 | ai_lp_xgboost | 2.924e+04 | 2.639e+04 | 0.8939 | 4.009e+05 | 5.25e+05 | 1.222e+06 | True |
| S5 | oracle_lp | 4.692e+04 | 8653 | 0.9848 | 6.13e+05 | 2.057e+05 | 1.27e+06 | True |
| S6 | no_predictive_maintenance | 0 | 1.126e+05 | 0.8737 | 0 | 2.076e+06 | 2.076e+06 | True |
| S6 | threshold | 4.175e+04 | 7.105e+04 | 0.8788 | 5.51e+05 | 1.329e+06 | 2.327e+06 | True |
| S6 | ai_lp_hybrid_random_forest | 6e+04 | 5.358e+04 | 0.8965 | 7.7e+05 | 1.014e+06 | 2.252e+06 | True |
| S6 | ai_lp_random_forest | 6e+04 | 5.266e+04 | 0.8763 | 7.7e+05 | 9.979e+05 | 2.278e+06 | True |
| S6 | ai_lp_xgboost | 2.711e+04 | 8.547e+04 | 0.8737 | 3.753e+05 | 1.588e+06 | 2.256e+06 | True |
| S6 | oracle_lp | 6e+04 | 5.258e+04 | 0.9318 | 7.7e+05 | 9.964e+05 | 2.228e+06 | True |

## Dredging strategies - mean over S1-S6

| strategy | planned_volume_m3 | remaining_shortfall_volume_m3 | compliance_fraction | total_cost_hcu |
|---|---|---|---|---|
| no_predictive_maintenance | 0 | 3.053e+04 | 0.9516 | 5.746e+05 |
| threshold | 1.734e+04 | 1.574e+04 | 0.9663 | 7.323e+05 |
| ai_lp_hybrid_random_forest | 1.962e+04 | 1.12e+04 | 0.963 | 6.711e+05 |
| ai_lp_random_forest | 1.846e+04 | 1.214e+04 | 0.9545 | 6.673e+05 |
| ai_lp_xgboost | 1.071e+04 | 1.984e+04 | 0.9529 | 6.543e+05 |
| oracle_lp | 1.989e+04 | 1.064e+04 | 0.9848 | 6.649e+05 |

## Physical sensitivity (S3 settings, 4 h runs)

| study | value | grid_nx | mean_speed_channel_ms | deposition_volume_nav_m3 | max_deposition_m | sediment_mass_error_m3 | wall_time_s |
|---|---|---|---|---|---|---|---|
| grid nx | 60 | 60 | 0.2635 | 6015 | 0.1759 | -2.256e-10 | 37.14 |
| grid nx | 90 | 90 | 0.2506 | 4955 | 0.2019 | 5.457e-10 | 94.77 |
| grid nx | 120 | 120 | 0.2342 | 4453 | 0.2189 | -4.075e-10 | 169.1 |
| CFL number | 0.2 | 60 | 0.2635 | 6015 | 0.176 | 3.492e-10 | 75.38 |
| CFL number | 0.3 | 60 | 0.2635 | 6015 | 0.1759 | 1.382e-10 | 53.4 |
| CFL number | 0.45 | 60 | 0.2635 | 6015 | 0.1759 | -2.256e-10 | 34.97 |
| Manning n | 0.018 | 60 | 0.2684 | 6327 | 0.173 | 4.366e-11 | 36.18 |
| Manning n | 0.022 | 60 | 0.2635 | 6015 | 0.1759 | -2.256e-10 | 33.54 |
| Manning n | 0.026 | 60 | 0.2583 | 5692 | 0.1793 | -4.948e-10 | 34.18 |
| Manning n | 0.03 | 60 | 0.2528 | 5371 | 0.1829 | -1.819e-10 | 33.15 |
| d50 [m] | 0.00015 | 60 | 0.2638 | 7517 | 0.2165 | 4.511e-10 | 30.09 |
| d50 [m] | 0.0002 | 60 | 0.2635 | 6015 | 0.1759 | -2.256e-10 | 29.46 |
| d50 [m] | 0.0003 | 60 | 0.2633 | 4453 | 0.1332 | 2.037e-10 | 29.58 |
| d50 [m] | 0.00045 | 60 | 0.2632 | 3358 | 0.1027 | 1.382e-10 | 28.83 |
| theta_cr factor | 0.8 | 60 | 0.2638 | 8068 | 0.1873 | 3.347e-10 | 28.96 |
| theta_cr factor | 1 | 60 | 0.2635 | 6015 | 0.1759 | -2.256e-10 | 27.91 |
| theta_cr factor | 1.2 | 60 | 0.2633 | 4427 | 0.166 | -3.347e-10 | 25.07 |
| current speed [m/s] | 0.3 | 60 | 0.121 | 910.7 | 0.07887 | -6.73e-11 | 23.27 |
| current speed [m/s] | 0.6 | 60 | 0.2635 | 6015 | 0.1759 | -2.256e-10 | 22.75 |
| current speed [m/s] | 0.9 | 60 | 0.4257 | 3.03e+04 | 0.5154 | -5.821e-11 | 20.87 |
