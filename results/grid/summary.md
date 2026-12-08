# Main grid: grid

159 final runs in 32 cells; 496 tuning runs; seeds per cell: {5: 31, 4: 1}

## Tuning

| model | optimizer | loss | points | diverged | best_val_loss | chosen_val_loss | errors | lr | wd | edge | best_epoch | epochs_run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear | adamw | dfl | 12 | 0 | 0.1281 | 0.1281 | 0 | 0.0030 | 0.0000 | False | 6.0000 | 11.0000 |
| linear | adamw | mse | 12 | 0 | 0.5560 | 0.5560 | 0 | 0.0003 | 0.0000 | False | 22.0000 | 27.0000 |
| linear | adamw | pairwise | 12 | 0 | 0.5347 | 0.5347 | 0 | 0.0010 | 0.0000 | False | 12.0000 | 17.0000 |
| linear | adamw | qlike | 12 | 0 | 0.3379 | 0.3379 | 0 | 0.0300 | 0.0000 | True | 20.0000 | 25.0000 |
| linear | muon | dfl | 14 | 0 | 0.1283 | 0.1283 | 0 | 0.0300 | 0.0100 | False | 2.0000 | 7.0000 |
| linear | muon | mse | 14 | 0 | 0.5559 | 0.5559 | 0 | 0.0010 | 0.0000 | False | 14.0000 | 19.0000 |
| linear | muon | pairwise | 14 | 0 | 0.5347 | 0.5347 | 0 | 0.0010 | 0.0000 | False | 12.0000 | 17.0000 |
| linear | muon | qlike | 14 | 0 | 0.3383 | 0.3383 | 0 | 0.0003 | 0.0000 | False | 47.0000 | 50.0000 |
| linear | sgd | dfl | 18 | 4 | 0.1283 | 0.1283 | 0 | 0.1000 | 0.0000 | False | 3.0000 | 8.0000 |
| linear | sgd | mse | 18 | 8 | 0.5559 | 0.5559 | 0 | 0.0030 | 0.0000 | False | 14.0000 | 19.0000 |
| linear | sgd | pairwise | 18 | 2 | 0.5347 | 0.5347 | 0 | 0.1000 | 0.0000 | False | 5.0000 | 10.0000 |
| linear | sgd | qlike | 18 | 8 | 0.3383 | 0.3899 | 0 | 0.0001 | 0.0001 | True | 50.0000 | 50.0000 |
| linear | sgdm | dfl | 18 | 4 | 0.1282 | 0.1282 | 0 | 0.0100 | 0.0000 | False | 5.0000 | 10.0000 |
| linear | sgdm | mse | 18 | 8 | 0.5555 | 0.5555 | 0 | 0.0010 | 0.0000 | False | 14.0000 | 19.0000 |
| linear | sgdm | pairwise | 18 | 4 | 0.5347 | 0.5347 | 0 | 0.0100 | 0.0000 | False | 12.0000 | 17.0000 |
| linear | sgdm | qlike | 18 | 8 | 0.3383 | 0.3383 | 0 | 0.0003 | 0.0000 | False | 31.0000 | 36.0000 |
| mlp | adamw | dfl | 12 | 0 | 0.1278 | 0.1278 | 0 | 0.0030 | 0.0100 | False | 9.0000 | 14.0000 |
| mlp | adamw | mse | 12 | 0 | 0.5548 | 0.5548 | 0 | 0.0100 | 0.0100 | False | 16.0000 | 21.0000 |
| mlp | adamw | pairwise | 12 | 0 | 0.5339 | 0.5339 | 0 | 0.0100 | 0.0100 | False | 8.0000 | 13.0000 |
| mlp | adamw | qlike | 12 | 0 | 0.3392 | 0.3392 | 0 | 0.0010 | 0.0100 | False | 20.0000 | 25.0000 |
| mlp | muon | dfl | 14 | 0 | 0.1279 | 0.1279 | 0 | 0.0030 | 0.0000 | False | 9.0000 | 14.0000 |
| mlp | muon | mse | 14 | 0 | 0.5554 | 0.5554 | 0 | 0.0003 | 0.0100 | False | 46.0000 | 50.0000 |
| mlp | muon | pairwise | 14 | 0 | 0.5341 | 0.5341 | 0 | 0.0010 | 0.0100 | False | 20.0000 | 25.0000 |
| mlp | muon | qlike | 14 | 0 | 0.3387 | 0.3387 | 0 | 0.0010 | 0.0100 | False | 19.0000 | 24.0000 |
| mlp | sgd | dfl | 18 | 0 | 0.1279 | 0.1279 | 0 | 1.0000 | 0.0001 | False | 4.0000 | 9.0000 |
| mlp | sgd | mse | 18 | 4 | 0.5565 | 0.5565 | 0 | 0.0300 | 0.0001 | False | 23.0000 | 28.0000 |
| mlp | sgd | pairwise | 18 | 2 | 0.5340 | 0.5340 | 0 | 1.0000 | 0.0001 | False | 25.0000 | 30.0000 |
| mlp | sgd | qlike | 18 | 4 | 0.3399 | 0.3399 | 0 | 0.1000 | 0.0001 | False | 13.0000 | 18.0000 |
| mlp | sgdm | dfl | 18 | 1 | 0.1280 | 0.1280 | 0 | 0.1000 | 0.0001 | False | 9.0000 | 14.0000 |
| mlp | sgdm | mse | 18 | 6 | 0.5563 | 0.5563 | 0 | 0.0300 | 0.0001 | False | 7.0000 | 12.0000 |
| mlp | sgdm | pairwise | 18 | 1 | 0.5340 | 0.5340 | 0 | 0.1000 | 0.0001 | False | 24.0000 | 29.0000 |
| mlp | sgdm | qlike | 18 | 6 | 0.3398 | 0.3398 | 0 | 0.0030 | 0.0001 | False | 31.0000 | 36.0000 |

Fallback cells (excluded from the attribution below): [('linear', 'sgd', 'qlike')]

## Variance shares, all cells (%)

| index | model | optimizer | loss | model:optimizer | model:loss | optimizer:loss | model:optimizer:loss | seed (residual) |
|---|---|---|---|---|---|---|---|---|
| test_nmse | 1.4 | 3.1 | 39.9 | 2.3 | 4.4 | 10.2 | 11.8 | 27.1 |
| test_nmse_cal | 13.4 | 5.2 | 44.8 | 3.4 | 2.8 | 12.5 | 15.1 | 2.9 |
| test_rank_corr | 3.0 | 5.5 | 52.9 | 4.1 | 3.6 | 15.3 | 13.8 | 1.7 |
| test_norm_regret | 7.3 | 5.6 | 45.0 | 4.4 | 5.6 | 15.4 | 14.8 | 1.9 |
| test_turnover | 3.1 | 3.9 | 63.4 | 3.7 | 3.2 | 10.7 | 11.3 | 0.8 |
| test_ann_vol | 44.2 | 5.6 | 16.4 | 2.5 | 2.7 | 6.5 | 15.2 | 6.9 |
| test_sharpe | 12.6 | 0.4 | 31.9 | 1.8 | 5.0 | 3.2 | 5.9 | 39.2 |
| test_net_sharpe | 7.9 | 4.7 | 43.2 | 5.3 | 3.7 | 12.8 | 15.9 | 6.5 |

## Cell means over seeds

| model | optimizer | loss | n | lr | test_nmse | test_nmse_cal | test_rank_corr | test_norm_regret | test_turnover | test_ann_vol | test_sharpe | test_net_sharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear | sgd | mse | 5 | 0.0030 | 0.4901 | 0.4909 | 0.6076 | 0.3699 | 0.2162 | 0.1709 | 0.6991 | 0.3800 |
| linear | sgd | qlike | 5 | 0.0001 | 0.6074 | 0.5629 | 0.5597 | 0.4156 | 0.4106 | 0.1753 | 0.6690 | 0.0786 |
| linear | sgd | pairwise | 5 | 0.1000 | 0.7556 | 0.5244 | 0.6168 | 0.3608 | 0.1588 | 0.1726 | 0.6599 | 0.4276 |
| linear | sgd | dfl | 5 | 0.1000 | 0.5991 | 0.5188 | 0.6164 | 0.3609 | 0.1672 | 0.1725 | 0.6645 | 0.4198 |
| linear | sgdm | mse | 5 | 0.0010 | 0.4904 | 0.4911 | 0.6074 | 0.3699 | 0.2170 | 0.1710 | 0.6967 | 0.3764 |
| linear | sgdm | qlike | 4 | 0.0003 | 0.5860 | 0.4911 | 0.6039 | 0.3726 | 0.2345 | 0.1706 | 0.7047 | 0.3579 |
| linear | sgdm | pairwise | 5 | 0.0100 | 0.7530 | 0.5245 | 0.6168 | 0.3608 | 0.1587 | 0.1726 | 0.6616 | 0.4295 |
| linear | sgdm | dfl | 5 | 0.0100 | 0.5897 | 0.5183 | 0.6165 | 0.3608 | 0.1676 | 0.1723 | 0.6596 | 0.4141 |
| linear | adamw | mse | 5 | 0.0003 | 0.4903 | 0.4910 | 0.6078 | 0.3697 | 0.2155 | 0.1710 | 0.6982 | 0.3802 |
| linear | adamw | qlike | 5 | 0.0300 | 0.5807 | 0.4910 | 0.6029 | 0.3736 | 0.2374 | 0.1705 | 0.7086 | 0.3574 |
| linear | adamw | pairwise | 5 | 0.0010 | 0.7550 | 0.5244 | 0.6168 | 0.3608 | 0.1585 | 0.1727 | 0.6609 | 0.4293 |
| linear | adamw | dfl | 5 | 0.0030 | 0.6002 | 0.5190 | 0.6164 | 0.3610 | 0.1652 | 0.1724 | 0.6601 | 0.4183 |
| linear | muon | mse | 5 | 0.0010 | 0.4904 | 0.4911 | 0.6079 | 0.3696 | 0.2153 | 0.1710 | 0.6918 | 0.3742 |
| linear | muon | qlike | 5 | 0.0003 | 0.5827 | 0.4910 | 0.6045 | 0.3721 | 0.2321 | 0.1705 | 0.7062 | 0.3629 |
| linear | muon | pairwise | 5 | 0.0010 | 0.7491 | 0.5233 | 0.6168 | 0.3609 | 0.1590 | 0.1726 | 0.6584 | 0.4259 |
| linear | muon | dfl | 5 | 0.0300 | 0.6531 | 0.5238 | 0.6148 | 0.3627 | 0.1745 | 0.1727 | 0.6803 | 0.4254 |
| mlp | sgd | mse | 5 | 0.0300 | 0.4854 | 0.4853 | 0.6087 | 0.3664 | 0.2080 | 0.1701 | 0.7026 | 0.3942 |
| mlp | sgd | qlike | 5 | 0.1000 | 0.5641 | 0.4861 | 0.6022 | 0.3703 | 0.2306 | 0.1688 | 0.7245 | 0.3800 |
| mlp | sgd | pairwise | 5 | 1.0000 | 0.7854 | 0.5131 | 0.6182 | 0.3586 | 0.1572 | 0.1707 | 0.6786 | 0.4462 |
| mlp | sgd | dfl | 5 | 1.0000 | 0.7387 | 0.5126 | 0.6172 | 0.3591 | 0.1550 | 0.1713 | 0.6866 | 0.4581 |
| mlp | sgdm | mse | 5 | 0.0300 | 0.4861 | 0.4846 | 0.6090 | 0.3656 | 0.2046 | 0.1692 | 0.7014 | 0.3962 |
| mlp | sgdm | qlike | 5 | 0.0030 | 0.5730 | 0.4858 | 0.6041 | 0.3690 | 0.2316 | 0.1688 | 0.7244 | 0.3784 |
| mlp | sgdm | pairwise | 5 | 0.1000 | 0.7797 | 0.5134 | 0.6184 | 0.3583 | 0.1521 | 0.1708 | 0.6846 | 0.4597 |
| mlp | sgdm | dfl | 5 | 0.1000 | 0.5970 | 0.5065 | 0.6179 | 0.3582 | 0.1551 | 0.1704 | 0.6889 | 0.4590 |
| mlp | adamw | mse | 5 | 0.0100 | 0.4841 | 0.4835 | 0.6102 | 0.3651 | 0.1952 | 0.1690 | 0.6893 | 0.3979 |
| mlp | adamw | qlike | 5 | 0.0010 | 0.5772 | 0.4866 | 0.6041 | 0.3691 | 0.2264 | 0.1690 | 0.7058 | 0.3679 |
| mlp | adamw | pairwise | 5 | 0.0100 | 0.7740 | 0.5103 | 0.6185 | 0.3579 | 0.1567 | 0.1703 | 0.6920 | 0.4596 |
| mlp | adamw | dfl | 5 | 0.0030 | 0.6177 | 0.5078 | 0.6180 | 0.3585 | 0.1526 | 0.1703 | 0.6995 | 0.4732 |
| mlp | muon | mse | 5 | 0.0003 | 0.4850 | 0.4852 | 0.6085 | 0.3671 | 0.2141 | 0.1706 | 0.6875 | 0.3708 |
| mlp | muon | qlike | 5 | 0.0010 | 0.5734 | 0.4874 | 0.6033 | 0.3702 | 0.2381 | 0.1700 | 0.7079 | 0.3547 |
| mlp | muon | pairwise | 5 | 0.0010 | 1.4938 | 0.5117 | 0.6181 | 0.3585 | 0.1600 | 0.1707 | 0.6818 | 0.4453 |
| mlp | muon | dfl | 5 | 0.0030 | 0.5702 | 0.5065 | 0.6171 | 0.3594 | 0.1635 | 0.1704 | 0.6898 | 0.4476 |
| -- | -- | har | 1 |  | 0.4982 | 0.5023 | 0.5948 | 0.3806 | 0.2589 | 0.1684 | 0.7375 | 0.3498 |
| -- | -- | trailing | 1 |  | 0.7281 | 0.6299 | 0.4756 | 0.4872 | 0.6102 | 0.1788 | 0.6110 | -0.2487 |
| -- | -- | ols | 1 |  | 0.4906 | 0.4913 | 0.6079 | 0.3694 | 0.2153 | 0.1710 | 0.6972 | 0.3796 |

## Variance shares (%)

| index | model | optimizer | loss | model:optimizer | model:loss | optimizer:loss | model:optimizer:loss | seed (residual) |
|---|---|---|---|---|---|---|---|---|
| test_nmse | 1.3 | 3.1 | 40.3 | 2.2 | 4.2 | 10.1 | 11.8 | 27.1 |
| test_nmse_cal | 10.7 | 0.7 | 83.8 | 0.1 | 1.1 | 0.2 | 0.3 | 3.1 |
| test_rank_corr | 0.1 | 0.4 | 96.3 | 0.1 | 0.4 | 0.3 | 0.2 | 2.2 |
| test_norm_regret | 5.6 | 0.7 | 89.7 | 0.2 | 0.2 | 0.3 | 0.3 | 3.0 |
| test_turnover | 0.3 | 1.1 | 95.8 | 0.3 | 0.5 | 0.3 | 0.2 | 1.4 |
| test_ann_vol | 46.7 | 2.6 | 34.4 | 1.3 | 1.7 | 2.3 | 1.7 | 9.3 |
| test_sharpe | 14.0 | 0.3 | 46.0 | 1.0 | 6.6 | 3.6 | 2.3 | 26.2 |
| test_net_sharpe | 6.2 | 1.6 | 76.2 | 1.4 | 2.4 | 0.9 | 0.3 | 11.2 |

Balanced: False (runs per cell [np.int64(4), np.int64(5)])

## Variance shares within MSE and QLIKE (%)

| index | model | optimizer | loss | model:optimizer | model:loss | optimizer:loss | model:optimizer:loss | seed (residual) |
|---|---|---|---|---|---|---|---|---|
| test_nmse | 0.0 | 3.0 | 95.5 | 0.0 | 0.1 | 0.1 | 0.1 | 1.1 |
| test_nmse_cal | 79.8 | 0.7 | 2.8 | 0.7 | 2.0 | 0.8 | 0.4 | 12.8 |
| test_rank_corr | 0.1 | 0.1 | 75.3 | 1.9 | 2.1 | 1.2 | 0.1 | 19.2 |
| test_norm_regret | 35.2 | 0.7 | 39.4 | 2.9 | 0.2 | 0.8 | 0.1 | 20.7 |
| test_turnover | 3.7 | 3.6 | 72.9 | 6.4 | 1.8 | 1.1 | 0.0 | 10.4 |
| test_ann_vol | 52.0 | 8.1 | 6.9 | 8.5 | 0.1 | 3.3 | 0.4 | 20.9 |
| test_sharpe | 2.0 | 5.9 | 25.0 | 4.2 | 1.8 | 0.2 | 0.3 | 60.6 |
| test_net_sharpe | 6.0 | 10.1 | 19.7 | 6.6 | 0.1 | 1.7 | 0.1 | 55.6 |

## Paired differences vs MSE (same model, optimizer, seed)

| index | test_nmse_cal | test_rank_corr | test_norm_regret | test_turnover | test_ann_vol | test_sharpe | test_net_sharpe | test_nmse_cal_ci | test_rank_corr_ci | test_norm_regret_ci | test_turnover_ci | test_ann_vol_ci | test_sharpe_ci | test_net_sharpe_ci | pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qlike | 0.0011 | -0.0050 | 0.0034 | 0.0232 | -0.0005 | 0.0167 | -0.0186 | 0.0006 | 0.0007 | 0.0006 | 0.0028 | 0.0002 | 0.0060 | 0.0069 | 34.0000 |
| pairwise | 0.0303 | 0.0092 | -0.0083 | -0.0531 | 0.0013 | -0.0236 | 0.0566 | 0.0011 | 0.0004 | 0.0004 | 0.0023 | 0.0003 | 0.0071 | 0.0064 | 40.0000 |
| dfl | 0.0263 | 0.0084 | -0.0078 | -0.0481 | 0.0012 | -0.0172 | 0.0557 | 0.0020 | 0.0004 | 0.0005 | 0.0023 | 0.0003 | 0.0077 | 0.0083 | 40.0000 |

## Paired differences vs AdamW (same model, loss, seed)

| index | test_nmse_cal | test_rank_corr | test_norm_regret | test_turnover | test_ann_vol | test_sharpe | test_net_sharpe | test_nmse_cal_ci | test_rank_corr_ci | test_norm_regret_ci | test_turnover_ci | test_ann_vol_ci | test_sharpe_ci | test_net_sharpe_ci | pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgd | 0.0012 | -0.0007 | 0.0006 | 0.0032 | 0.0003 | 0.0014 | -0.0029 | 0.0013 | 0.0005 | 0.0005 | 0.0027 | 0.0003 | 0.0052 | 0.0049 | 35.0000 |
| sgdm | 0.0002 | -0.0001 | -0.0001 | 0.0018 | 0.0001 | 0.0011 | -0.0014 | 0.0009 | 0.0004 | 0.0003 | 0.0018 | 0.0001 | 0.0044 | 0.0042 | 39.0000 |
| muon | 0.0008 | -0.0004 | 0.0006 | 0.0061 | 0.0004 | -0.0013 | -0.0096 | 0.0011 | 0.0004 | 0.0005 | 0.0028 | 0.0003 | 0.0049 | 0.0060 | 40.0000 |

## Paired differences MLP - linear (same optimizer, loss, seed)

| index | test_nmse_cal | test_rank_corr | test_norm_regret | test_turnover | test_ann_vol | test_sharpe | test_net_sharpe | test_nmse_cal_ci | test_rank_corr_ci | test_norm_regret_ci | test_turnover_ci | test_ann_vol_ci | test_sharpe_ci | test_net_sharpe_ci | pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | -0.0090 | 0.0012 | -0.0030 | -0.0072 | -0.0016 | 0.0141 | 0.0221 | 0.0012 | 0.0003 | 0.0003 | 0.0019 | 0.0002 | 0.0048 | 0.0055 | 74.0000 |

## Variance shares within each loss (%), with the range of cell means and the mean seed sd

| loss | metric | range | seed_sd | model | optimizer | model:optimizer | seed (residual) |
|---|---|---|---|---|---|---|---|
| MSE | NMSE (cal.) | 0.0076 | 0.0010 | 87.9440 | 1.0725 | 1.2110 | 9.7726 |
| MSE | Norm. regret | 0.0049 | 0.0009 | 71.4598 | 3.0636 | 3.4635 | 22.0131 |
| MSE | Turnover | 0.0218 | 0.0031 | 42.8358 | 17.9189 | 18.6515 | 20.5938 |
| MSE | Ann. vol. | 0.0020 | 0.0004 | 47.5332 | 12.2434 | 12.6794 | 27.5440 |
| QLIKE | NMSE (cal.) | 0.0054 | 0.0009 | 77.4972 | 1.6620 | 1.6181 | 19.2227 |
| QLIKE | Norm. regret | 0.0046 | 0.0013 | 50.7809 | 3.0118 | 5.3734 | 40.8339 |
| QLIKE | Turnover | 0.0117 | 0.0045 | 5.7397 | 4.4692 | 27.6243 | 62.1669 |
| QLIKE | Ann. vol. | 0.0018 | 0.0004 | 62.7456 | 11.0106 | 8.5733 | 17.6706 |
| Pairwise | NMSE (cal.) | 0.0142 | 0.0013 | 92.3610 | 1.2861 | 0.9129 | 5.4400 |
| Pairwise | Norm. regret | 0.0030 | 0.0004 | 90.0475 | 1.0242 | 1.1360 | 7.7922 |
| Pairwise | Turnover | 0.0078 | 0.0015 | 15.8290 | 27.0305 | 23.9776 | 33.1629 |
| Pairwise | Ann. vol. | 0.0024 | 0.0003 | 89.4028 | 0.7290 | 1.4072 | 8.4610 |
| SPO+ | NMSE (cal.) | 0.0174 | 0.0049 | 54.3041 | 2.8956 | 6.2739 | 36.5264 |
| SPO+ | Norm. regret | 0.0045 | 0.0005 | 69.2425 | 14.6410 | 3.3784 | 12.7382 |
| SPO+ | Turnover | 0.0219 | 0.0049 | 50.7962 | 20.1318 | 0.1314 | 28.9406 |
| SPO+ | Ann. vol. | 0.0024 | 0.0004 | 79.7768 | 4.4015 | 3.9103 | 11.9115 |

## Disagreement between runs that differ in one factor

| differs | pairs | names | names_sd | rank | turnover_gap |
|---|---|---|---|---|---|
| seed | 306 | 0.0394 | 0.0298 | 0.0037 | 0.0042 |
| optimizer | 223 | 0.0378 | 0.0266 | 0.0032 | 0.0055 |
| loss | 222 | 0.0899 | 0.0346 | 0.0146 | 0.0455 |
| model | 74 | 0.0631 | 0.0232 | 0.0068 | 0.0085 |

## Disagreement with closed-form OLS (mean over seeds)

| model | optimizer | loss | names_vs_ols | rank_vs_ols |
|---|---|---|---|---|
| linear | adamw | dfl | 0.0885 | 0.0121 |
| linear | adamw | mse | 0.0048 | 0.0000 |
| linear | adamw | pairwise | 0.0993 | 0.0150 |
| linear | adamw | qlike | 0.0434 | 0.0028 |
| linear | muon | dfl | 0.1047 | 0.0163 |
| linear | muon | mse | 0.0080 | 0.0001 |
| linear | muon | pairwise | 0.0979 | 0.0145 |
| linear | muon | qlike | 0.0348 | 0.0017 |
| linear | sgd | dfl | 0.0883 | 0.0119 |
| linear | sgd | mse | 0.0063 | 0.0001 |
| linear | sgd | pairwise | 0.0996 | 0.0150 |
| linear | sgdm | dfl | 0.0872 | 0.0116 |
| linear | sgdm | mse | 0.0107 | 0.0002 |
| linear | sgdm | pairwise | 0.0998 | 0.0151 |
| linear | sgdm | qlike | 0.0382 | 0.0021 |
| mlp | adamw | dfl | 0.1162 | 0.0166 |
| mlp | adamw | mse | 0.0572 | 0.0054 |
| mlp | adamw | pairwise | 0.1130 | 0.0177 |
| mlp | adamw | qlike | 0.0943 | 0.0136 |
| mlp | muon | dfl | 0.1255 | 0.0198 |
| mlp | muon | mse | 0.0648 | 0.0065 |
| mlp | muon | pairwise | 0.1171 | 0.0190 |
| mlp | muon | qlike | 0.1098 | 0.0170 |
| mlp | sgd | dfl | 0.1138 | 0.0165 |
| mlp | sgd | mse | 0.0647 | 0.0066 |
| mlp | sgd | pairwise | 0.1082 | 0.0163 |
| mlp | sgd | qlike | 0.0966 | 0.0150 |
| mlp | sgdm | dfl | 0.1136 | 0.0156 |
| mlp | sgdm | mse | 0.0557 | 0.0056 |
| mlp | sgdm | pairwise | 0.1118 | 0.0172 |
| mlp | sgdm | qlike | 0.0994 | 0.0139 |
