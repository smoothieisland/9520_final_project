# Main grid: grid_paper_fixed

160 final runs in 32 cells; 32 tuning runs; seeds per cell: {5: 32}

## Tuning

| model | optimizer | loss | points | diverged | best_val_loss | chosen_val_loss | errors | lr | wd | edge | best_epoch | epochs_run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear | adamw | dfl | 1 | 0 | 0.1291 | 0.1291 | 0 | 0.0030 | 0.0000 | False | 6.0000 | 11.0000 |
| linear | adamw | mse | 1 | 0 | 0.5568 | 0.5568 | 0 | 0.0003 | 0.0000 | False | 14.0000 | 19.0000 |
| linear | adamw | pairwise | 1 | 0 | 0.5374 | 0.5374 | 0 | 0.0010 | 0.0000 | False | 12.0000 | 17.0000 |
| linear | adamw | qlike | 1 | 0 | 0.3334 | 0.3334 | 0 | 0.0300 | 0.0000 | True | 6.0000 | 11.0000 |
| linear | muon | dfl | 1 | 0 | 0.1293 | 0.1293 | 0 | 0.0300 | 0.0100 | False | 3.0000 | 8.0000 |
| linear | muon | mse | 1 | 0 | 0.5563 | 0.5563 | 0 | 0.0010 | 0.0000 | False | 14.0000 | 19.0000 |
| linear | muon | pairwise | 1 | 0 | 0.5374 | 0.5374 | 0 | 0.0010 | 0.0000 | False | 12.0000 | 17.0000 |
| linear | muon | qlike | 1 | 0 | 0.3332 | 0.3332 | 0 | 0.0003 | 0.0000 | False | 47.0000 | 50.0000 |
| linear | sgd | dfl | 1 | 0 | 0.1293 | 0.1293 | 0 | 0.1000 | 0.0000 | False | 4.0000 | 9.0000 |
| linear | sgd | mse | 1 | 0 | 0.5565 | 0.5565 | 0 | 0.0030 | 0.0000 | False | 14.0000 | 19.0000 |
| linear | sgd | pairwise | 1 | 0 | 0.5374 | 0.5374 | 0 | 0.1000 | 0.0000 | False | 12.0000 | 17.0000 |
| linear | sgd | qlike | 1 | 0 | 0.3880 | 0.3880 | 0 | 0.0001 | 0.0001 | True | 50.0000 | 50.0000 |
| linear | sgdm | dfl | 1 | 0 | 0.1292 | 0.1292 | 0 | 0.0100 | 0.0000 | False | 11.0000 | 16.0000 |
| linear | sgdm | mse | 1 | 0 | 0.5568 | 0.5568 | 0 | 0.0010 | 0.0000 | False | 6.0000 | 11.0000 |
| linear | sgdm | pairwise | 1 | 0 | 0.5374 | 0.5374 | 0 | 0.0100 | 0.0000 | False | 12.0000 | 17.0000 |
| linear | sgdm | qlike | 1 | 0 | 0.3333 | 0.3333 | 0 | 0.0003 | 0.0000 | False | 20.0000 | 25.0000 |
| mlp | adamw | dfl | 1 | 0 | 0.1287 | 0.1287 | 0 | 0.0030 | 0.0100 | False | 13.0000 | 18.0000 |
| mlp | adamw | mse | 1 | 0 | 0.5554 | 0.5554 | 0 | 0.0100 | 0.0100 | False | 16.0000 | 21.0000 |
| mlp | adamw | pairwise | 1 | 0 | 0.5366 | 0.5366 | 0 | 0.0100 | 0.0100 | False | 8.0000 | 13.0000 |
| mlp | adamw | qlike | 1 | 0 | 0.3346 | 0.3346 | 0 | 0.0010 | 0.0100 | False | 10.0000 | 15.0000 |
| mlp | muon | dfl | 1 | 0 | 0.1289 | 0.1289 | 0 | 0.0030 | 0.0000 | False | 9.0000 | 14.0000 |
| mlp | muon | mse | 1 | 0 | 0.5567 | 0.5567 | 0 | 0.0003 | 0.0100 | False | 46.0000 | 50.0000 |
| mlp | muon | pairwise | 1 | 0 | 0.5368 | 0.5368 | 0 | 0.0010 | 0.0100 | False | 20.0000 | 25.0000 |
| mlp | muon | qlike | 1 | 0 | 0.3333 | 0.3333 | 0 | 0.0010 | 0.0100 | False | 20.0000 | 25.0000 |
| mlp | sgd | dfl | 1 | 0 | 0.1288 | 0.1288 | 0 | 1.0000 | 0.0001 | False | 4.0000 | 9.0000 |
| mlp | sgd | mse | 1 | 0 | 0.5575 | 0.5575 | 0 | 0.0300 | 0.0001 | False | 23.0000 | 28.0000 |
| mlp | sgd | pairwise | 1 | 0 | 0.5367 | 0.5367 | 0 | 1.0000 | 0.0001 | False | 25.0000 | 30.0000 |
| mlp | sgd | qlike | 1 | 0 | 0.3339 | 0.3339 | 0 | 0.1000 | 0.0001 | False | 13.0000 | 18.0000 |
| mlp | sgdm | dfl | 1 | 0 | 0.1288 | 0.1288 | 0 | 0.1000 | 0.0001 | False | 13.0000 | 18.0000 |
| mlp | sgdm | mse | 1 | 0 | 0.5560 | 0.5560 | 0 | 0.0300 | 0.0001 | False | 16.0000 | 21.0000 |
| mlp | sgdm | pairwise | 1 | 0 | 0.5367 | 0.5367 | 0 | 0.1000 | 0.0001 | False | 24.0000 | 29.0000 |
| mlp | sgdm | qlike | 1 | 0 | 0.3343 | 0.3343 | 0 | 0.0030 | 0.0001 | False | 36.0000 | 41.0000 |

Fallback cells (excluded from the attribution below): []

## Variance shares, all cells (%)

| index | model | optimizer | loss | model:optimizer | model:loss | optimizer:loss | model:optimizer:loss | seed (residual) |
|---|---|---|---|---|---|---|---|---|
| test_nmse | 2.7 | 3.3 | 37.7 | 2.4 | 4.4 | 11.6 | 13.6 | 24.4 |
| test_nmse_cal | 2.8 | 9.4 | 15.2 | 8.0 | 5.3 | 27.8 | 28.4 | 3.2 |
| test_rank_corr | 2.8 | 5.0 | 53.2 | 4.3 | 4.0 | 14.8 | 14.1 | 1.8 |
| test_norm_regret | 5.7 | 4.4 | 51.2 | 4.1 | 6.3 | 13.4 | 13.1 | 1.7 |
| test_turnover | 3.1 | 3.8 | 63.3 | 3.6 | 3.3 | 10.8 | 11.2 | 0.8 |
| test_ann_vol | 1.2 | 0.6 | 83.1 | 1.1 | 4.9 | 2.8 | 1.8 | 4.6 |
| test_sharpe | 3.3 | 2.0 | 14.7 | 5.6 | 1.0 | 3.0 | 7.7 | 62.8 |
| test_net_sharpe | 3.9 | 3.6 | 60.4 | 4.6 | 2.9 | 9.3 | 12.0 | 3.2 |

## Cell means over seeds

| model | optimizer | loss | n | lr | test_nmse | test_nmse_cal | test_rank_corr | test_norm_regret | test_turnover | test_ann_vol | test_sharpe | test_net_sharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear | sgd | mse | 5 | 0.0030 | 0.5757 | 0.5754 | 0.6005 | 0.3789 | 0.2155 | 0.1258 | 1.1270 | 0.6949 |
| linear | sgd | qlike | 5 | 0.0001 | 0.7159 | 0.6467 | 0.5498 | 0.4267 | 0.4134 | 0.1278 | 1.1142 | 0.2990 |
| linear | sgd | pairwise | 5 | 0.1000 | 0.7791 | 0.5859 | 0.6103 | 0.3662 | 0.1583 | 0.1239 | 1.1412 | 0.8184 |
| linear | sgd | dfl | 5 | 0.1000 | 0.6516 | 0.5840 | 0.6099 | 0.3670 | 0.1647 | 0.1240 | 1.1435 | 0.8081 |
| linear | sgdm | mse | 5 | 0.0010 | 0.5760 | 0.5759 | 0.6000 | 0.3795 | 0.2165 | 0.1258 | 1.1280 | 0.6937 |
| linear | sgdm | qlike | 5 | 0.0003 | 0.7004 | 0.5783 | 0.5958 | 0.3823 | 0.2351 | 0.1262 | 1.1351 | 0.6650 |
| linear | sgdm | pairwise | 5 | 0.0100 | 0.7823 | 0.5858 | 0.6103 | 0.3664 | 0.1580 | 0.1238 | 1.1415 | 0.8194 |
| linear | sgdm | dfl | 5 | 0.0100 | 0.6629 | 0.5838 | 0.6099 | 0.3669 | 0.1644 | 0.1240 | 1.1448 | 0.8102 |
| linear | adamw | mse | 5 | 0.0003 | 0.5757 | 0.5755 | 0.6006 | 0.3786 | 0.2146 | 0.1258 | 1.1340 | 0.7036 |
| linear | adamw | qlike | 5 | 0.0300 | 0.7008 | 0.5795 | 0.5947 | 0.3836 | 0.2390 | 0.1263 | 1.1542 | 0.6769 |
| linear | adamw | pairwise | 5 | 0.0010 | 0.7793 | 0.5858 | 0.6103 | 0.3662 | 0.1581 | 0.1238 | 1.1423 | 0.8198 |
| linear | adamw | dfl | 5 | 0.0030 | 0.6610 | 0.5848 | 0.6100 | 0.3670 | 0.1611 | 0.1239 | 1.1487 | 0.8206 |
| linear | muon | mse | 5 | 0.0010 | 0.5755 | 0.5754 | 0.6005 | 0.3787 | 0.2162 | 0.1258 | 1.1315 | 0.6978 |
| linear | muon | qlike | 5 | 0.0003 | 0.6995 | 0.5774 | 0.5970 | 0.3814 | 0.2318 | 0.1261 | 1.1345 | 0.6706 |
| linear | muon | pairwise | 5 | 0.0010 | 0.7785 | 0.5856 | 0.6103 | 0.3663 | 0.1585 | 0.1238 | 1.1413 | 0.8180 |
| linear | muon | dfl | 5 | 0.0300 | 0.7087 | 0.5888 | 0.6084 | 0.3687 | 0.1705 | 0.1240 | 1.1584 | 0.8116 |
| mlp | sgd | mse | 5 | 0.0300 | 0.5764 | 0.5764 | 0.6015 | 0.3750 | 0.2085 | 0.1252 | 1.1457 | 0.7257 |
| mlp | sgd | qlike | 5 | 0.1000 | 0.6817 | 0.5821 | 0.5955 | 0.3784 | 0.2299 | 0.1257 | 1.1606 | 0.6994 |
| mlp | sgd | pairwise | 5 | 1.0000 | 0.8009 | 0.5850 | 0.6114 | 0.3651 | 0.1555 | 0.1241 | 1.1418 | 0.8254 |
| mlp | sgd | dfl | 5 | 1.0000 | 0.8029 | 0.5843 | 0.6103 | 0.3660 | 0.1549 | 0.1240 | 1.1605 | 0.8452 |
| mlp | sgdm | mse | 5 | 0.0300 | 0.5765 | 0.5753 | 0.6029 | 0.3739 | 0.2022 | 0.1254 | 1.1442 | 0.7371 |
| mlp | sgdm | qlike | 5 | 0.0030 | 0.6960 | 0.5823 | 0.5960 | 0.3785 | 0.2327 | 0.1257 | 1.1562 | 0.6891 |
| mlp | sgdm | pairwise | 5 | 0.1000 | 0.7900 | 0.5851 | 0.6115 | 0.3650 | 0.1558 | 0.1241 | 1.1392 | 0.8224 |
| mlp | sgdm | dfl | 5 | 0.1000 | 0.7298 | 0.5823 | 0.6107 | 0.3658 | 0.1566 | 0.1241 | 1.1568 | 0.8381 |
| mlp | adamw | mse | 5 | 0.0100 | 0.5774 | 0.5764 | 0.6016 | 0.3750 | 0.1987 | 0.1255 | 1.1300 | 0.7306 |
| mlp | adamw | qlike | 5 | 0.0010 | 0.6925 | 0.5817 | 0.5965 | 0.3776 | 0.2254 | 0.1257 | 1.1368 | 0.6844 |
| mlp | adamw | pairwise | 5 | 0.0100 | 0.7939 | 0.5850 | 0.6116 | 0.3653 | 0.1521 | 0.1240 | 1.1537 | 0.8441 |
| mlp | adamw | dfl | 5 | 0.0030 | 0.7454 | 0.5820 | 0.6110 | 0.3658 | 0.1525 | 0.1241 | 1.1733 | 0.8631 |
| mlp | muon | mse | 5 | 0.0003 | 0.5756 | 0.5755 | 0.6018 | 0.3749 | 0.2095 | 0.1254 | 1.1273 | 0.7059 |
| mlp | muon | qlike | 5 | 0.0010 | 0.6959 | 0.5810 | 0.5964 | 0.3783 | 0.2350 | 0.1256 | 1.1232 | 0.6514 |
| mlp | muon | pairwise | 5 | 0.0010 | 1.3790 | 0.5853 | 0.6112 | 0.3652 | 0.1595 | 0.1241 | 1.1361 | 0.8116 |
| mlp | muon | dfl | 5 | 0.0030 | 0.6768 | 0.5832 | 0.6100 | 0.3667 | 0.1627 | 0.1243 | 1.1556 | 0.8252 |
| -- | -- | trailing | 1 |  | 0.8933 | 0.7217 | 0.4651 | 0.4999 | 0.6108 | 0.1347 | 1.0964 | -0.0459 |
| -- | -- | har | 1 |  | 0.5923 | 0.5952 | 0.5871 | 0.3910 | 0.2570 | 0.1261 | 1.1531 | 0.6389 |
| -- | -- | ols | 1 |  | 0.5758 | 0.5754 | 0.6008 | 0.3786 | 0.2152 | 0.1258 | 1.1362 | 0.7047 |

## The paper's bottom-quintile portfolio (cell means over seeds)

| model | optimizer | loss | turnover | ann_return | ann_vol | sharpe | size |
|---|---|---|---|---|---|---|---|
| linear | adamw | dfl | 0.1594 | 0.1435 | 0.1238 | 1.1594 | 98.0026 |
| linear | adamw | mse | 0.2139 | 0.1431 | 0.1254 | 1.1410 | 98.0026 |
| linear | adamw | pairwise | 0.1565 | 0.1423 | 0.1236 | 1.1512 | 98.0026 |
| linear | adamw | qlike | 0.2389 | 0.1443 | 0.1260 | 1.1452 | 98.0026 |
| linear | muon | dfl | 0.1690 | 0.1446 | 0.1239 | 1.1673 | 98.0026 |
| linear | muon | mse | 0.2156 | 0.1430 | 0.1255 | 1.1396 | 98.0026 |
| linear | muon | pairwise | 0.1566 | 0.1418 | 0.1236 | 1.1470 | 98.0026 |
| linear | muon | qlike | 0.2319 | 0.1440 | 0.1258 | 1.1447 | 98.0026 |
| linear | sgd | dfl | 0.1630 | 0.1429 | 0.1237 | 1.1554 | 98.0026 |
| linear | sgd | mse | 0.2148 | 0.1429 | 0.1255 | 1.1388 | 98.0026 |
| linear | sgd | pairwise | 0.1566 | 0.1418 | 0.1237 | 1.1466 | 98.0026 |
| linear | sgd | qlike | 0.4152 | 0.1398 | 0.1275 | 1.0971 | 98.0026 |
| linear | sgdm | dfl | 0.1628 | 0.1436 | 0.1238 | 1.1599 | 98.0026 |
| linear | sgdm | mse | 0.2160 | 0.1425 | 0.1255 | 1.1355 | 98.0026 |
| linear | sgdm | pairwise | 0.1562 | 0.1421 | 0.1236 | 1.1495 | 98.0026 |
| linear | sgdm | qlike | 0.2352 | 0.1441 | 0.1259 | 1.1440 | 98.0026 |
| mlp | adamw | dfl | 0.1509 | 0.1447 | 0.1240 | 1.1674 | 98.0026 |
| mlp | adamw | mse | 0.1978 | 0.1424 | 0.1252 | 1.1376 | 98.0033 |
| mlp | adamw | pairwise | 0.1502 | 0.1429 | 0.1237 | 1.1549 | 98.0026 |
| mlp | adamw | qlike | 0.2248 | 0.1419 | 0.1254 | 1.1314 | 98.0026 |
| mlp | muon | dfl | 0.1612 | 0.1430 | 0.1240 | 1.1530 | 98.0026 |
| mlp | muon | mse | 0.2090 | 0.1424 | 0.1251 | 1.1382 | 98.0026 |
| mlp | muon | pairwise | 0.1580 | 0.1411 | 0.1239 | 1.1396 | 98.0026 |
| mlp | muon | qlike | 0.2349 | 0.1417 | 0.1254 | 1.1298 | 98.0026 |
| mlp | sgd | dfl | 0.1533 | 0.1443 | 0.1238 | 1.1656 | 98.0026 |
| mlp | sgd | mse | 0.2076 | 0.1440 | 0.1250 | 1.1517 | 98.0026 |
| mlp | sgd | pairwise | 0.1541 | 0.1414 | 0.1238 | 1.1424 | 98.0026 |
| mlp | sgd | qlike | 0.2298 | 0.1451 | 0.1255 | 1.1563 | 98.0026 |
| mlp | sgdm | dfl | 0.1551 | 0.1428 | 0.1238 | 1.1532 | 98.0026 |
| mlp | sgdm | mse | 0.2013 | 0.1423 | 0.1251 | 1.1378 | 98.0026 |
| mlp | sgdm | pairwise | 0.1542 | 0.1413 | 0.1238 | 1.1413 | 98.0026 |
| mlp | sgdm | qlike | 0.2324 | 0.1444 | 0.1254 | 1.1519 | 98.0026 |
|  |  | trailing | 0.6152 | 0.1451 | 0.1347 | 1.0770 | 98.0026 |
|  |  | har | 0.2572 | 0.1458 | 0.1258 | 1.1591 | 98.0026 |
|  |  | ols | 0.2141 | 0.1442 | 0.1254 | 1.1497 | 98.0026 |

## Variance shares (%)

| index | model | optimizer | loss | model:optimizer | model:loss | optimizer:loss | model:optimizer:loss | seed (residual) |
|---|---|---|---|---|---|---|---|---|
| test_nmse | 2.7 | 3.3 | 37.7 | 2.4 | 4.4 | 11.6 | 13.6 | 24.4 |
| test_nmse_cal | 2.8 | 9.4 | 15.2 | 8.0 | 5.3 | 27.8 | 28.4 | 3.2 |
| test_rank_corr | 2.8 | 5.0 | 53.2 | 4.3 | 4.0 | 14.8 | 14.1 | 1.8 |
| test_norm_regret | 5.7 | 4.4 | 51.2 | 4.1 | 6.3 | 13.4 | 13.1 | 1.7 |
| test_turnover | 3.1 | 3.8 | 63.3 | 3.6 | 3.3 | 10.8 | 11.2 | 0.8 |
| test_ann_vol | 1.2 | 0.6 | 83.1 | 1.1 | 4.9 | 2.8 | 1.8 | 4.6 |
| test_sharpe | 3.3 | 2.0 | 14.7 | 5.6 | 1.0 | 3.0 | 7.7 | 62.8 |
| test_net_sharpe | 3.9 | 3.6 | 60.4 | 4.6 | 2.9 | 9.3 | 12.0 | 3.2 |

Balanced: True (runs per cell [np.int64(5)])

## Variance shares within MSE and QLIKE (%)

| index | model | optimizer | loss | model:optimizer | model:loss | optimizer:loss | model:optimizer:loss | seed (residual) |
|---|---|---|---|---|---|---|---|---|
| test_nmse | 0.2 | 0.0 | 97.6 | 0.3 | 0.3 | 0.0 | 0.3 | 1.3 |
| test_nmse_cal | 3.8 | 19.3 | 14.3 | 18.1 | 4.2 | 18.7 | 19.0 | 2.5 |
| test_rank_corr | 7.3 | 17.3 | 19.8 | 15.3 | 4.3 | 16.6 | 16.4 | 3.0 |
| test_norm_regret | 16.1 | 15.9 | 13.8 | 15.0 | 5.1 | 15.4 | 15.7 | 2.9 |
| test_turnover | 9.6 | 16.5 | 21.6 | 15.3 | 3.9 | 14.8 | 17.0 | 1.2 |
| test_ann_vol | 26.1 | 6.9 | 18.4 | 9.5 | 3.7 | 10.6 | 5.7 | 19.2 |
| test_sharpe | 2.7 | 3.2 | 1.4 | 13.5 | 0.1 | 1.4 | 2.5 | 75.0 |
| test_net_sharpe | 10.3 | 14.3 | 16.2 | 18.7 | 3.5 | 13.5 | 17.4 | 5.9 |

## Paired differences vs MSE (same model, optimizer, seed)

| index | test_nmse_cal | test_rank_corr | test_norm_regret | test_turnover | test_ann_vol | test_sharpe | test_net_sharpe | test_nmse_cal_ci | test_rank_corr_ci | test_norm_regret_ci | test_turnover_ci | test_ann_vol_ci | test_sharpe_ci | test_net_sharpe_ci | pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qlike | 0.0129 | -0.0110 | 0.0091 | 0.0451 | 0.0005 | 0.0059 | -0.0817 | 0.0073 | 0.0050 | 0.0049 | 0.0189 | 0.0002 | 0.0107 | 0.0403 | 40.0000 |
| pairwise | 0.0097 | 0.0097 | -0.0111 | -0.0532 | -0.0016 | 0.0087 | 0.1112 | 0.0004 | 0.0003 | 0.0006 | 0.0020 | 0.0001 | 0.0047 | 0.0066 | 40.0000 |
| dfl | 0.0084 | 0.0089 | -0.0101 | -0.0493 | -0.0015 | 0.0217 | 0.1166 | 0.0010 | 0.0004 | 0.0006 | 0.0018 | 0.0001 | 0.0059 | 0.0062 | 40.0000 |

## Paired differences vs AdamW (same model, loss, seed)

| index | test_nmse_cal | test_rank_corr | test_norm_regret | test_turnover | test_ann_vol | test_sharpe | test_net_sharpe | test_nmse_cal_ci | test_rank_corr_ci | test_norm_regret_ci | test_turnover_ci | test_ann_vol_ci | test_sharpe_ci | test_net_sharpe_ci | pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgd | 0.0086 | -0.0059 | 0.0055 | 0.0249 | 0.0002 | -0.0048 | -0.0534 | 0.0073 | 0.0048 | 0.0047 | 0.0185 | 0.0002 | 0.0117 | 0.0414 | 40.0000 |
| sgdm | -0.0002 | 0.0001 | -0.0001 | 0.0025 | -0.0000 | -0.0034 | -0.0085 | 0.0005 | 0.0005 | 0.0005 | 0.0022 | 0.0001 | 0.0065 | 0.0066 | 40.0000 |
| muon | 0.0002 | -0.0001 | 0.0001 | 0.0053 | -0.0000 | -0.0082 | -0.0189 | 0.0009 | 0.0006 | 0.0006 | 0.0026 | 0.0001 | 0.0067 | 0.0072 | 40.0000 |

## Paired differences MLP - linear (same optimizer, loss, seed)

| index | test_nmse_cal | test_rank_corr | test_norm_regret | test_turnover | test_ann_vol | test_sharpe | test_net_sharpe | test_nmse_cal_ci | test_rank_corr_ci | test_norm_regret_ci | test_turnover_ci | test_ann_vol_ci | test_sharpe_ci | test_net_sharpe_ci | pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | -0.0041 | 0.0038 | -0.0055 | -0.0178 | -0.0002 | 0.0075 | 0.0419 | 0.0036 | 0.0025 | 0.0026 | 0.0098 | 0.0001 | 0.0065 | 0.0220 | 80.0000 |

## Variance shares within each loss (%), with the range of cell means and the mean seed sd

| loss | metric | range | seed_sd | model | optimizer | model:optimizer | seed (residual) |
|---|---|---|---|---|---|---|---|
| MSE | NMSE (cal.) | 0.0011 | 0.0006 | 3.3290 | 6.5535 | 12.6195 | 77.4980 |
| MSE | Norm. regret | 0.0056 | 0.0008 | 83.4161 | 0.1425 | 3.0565 | 13.3849 |
| MSE | Turnover | 0.0178 | 0.0029 | 60.4591 | 11.6733 | 8.6596 | 19.2080 |
| MSE | Ann. vol. | 0.0006 | 0.0001 | 64.6135 | 4.5101 | 4.8482 | 26.0281 |
| QLIKE | NMSE (cal.) | 0.0692 | 0.0030 | 9.3981 | 44.3875 | 43.4322 | 2.7821 |
| QLIKE | Norm. regret | 0.0491 | 0.0024 | 23.3034 | 37.2011 | 36.2902 | 3.2053 |
| QLIKE | Turnover | 0.1880 | 0.0068 | 16.5774 | 40.3935 | 41.6815 | 1.3477 |
| QLIKE | Ann. vol. | 0.0022 | 0.0003 | 33.5071 | 23.2156 | 20.0242 | 23.2530 |
| Pairwise | NMSE (cal.) | 0.0009 | 0.0005 | 27.4700 | 0.2075 | 2.7386 | 69.5838 |
| Pairwise | Norm. regret | 0.0014 | 0.0003 | 71.4100 | 0.3894 | 2.0906 | 26.1100 |
| Pairwise | Turnover | 0.0074 | 0.0022 | 15.3680 | 18.0715 | 14.8099 | 51.7506 |
| Pairwise | Ann. vol. | 0.0003 | 0.0001 | 57.7176 | 2.8655 | 0.6792 | 38.7377 |
| SPO+ | NMSE (cal.) | 0.0067 | 0.0020 | 16.9685 | 15.6231 | 13.6927 | 53.7156 |
| SPO+ | Norm. regret | 0.0029 | 0.0006 | 39.8746 | 26.3935 | 3.6276 | 30.1043 |
| SPO+ | Turnover | 0.0179 | 0.0049 | 35.3252 | 24.4480 | 0.3438 | 39.8831 |
| SPO+ | Ann. vol. | 0.0004 | 0.0002 | 11.0073 | 8.9670 | 5.7540 | 74.2717 |

## Disagreement between runs that differ in one factor

| differs | pairs | names | names_sd | rank | turnover_gap |
|---|---|---|---|---|---|
| seed | 320 | 0.0495 | 0.0641 | 0.0091 | 0.0051 |
| optimizer | 240 | 0.0527 | 0.0643 | 0.0096 | 0.0162 |
| loss | 240 | 0.1000 | 0.0581 | 0.0200 | 0.0577 |
| model | 80 | 0.0764 | 0.0617 | 0.0137 | 0.0188 |

## Disagreement with closed-form OLS (mean over seeds)

| model | optimizer | loss | names_vs_ols | rank_vs_ols |
|---|---|---|---|---|
| linear | adamw | dfl | 0.0914 | 0.0126 |
| linear | adamw | mse | 0.0062 | 0.0001 |
| linear | adamw | pairwise | 0.0969 | 0.0142 |
| linear | adamw | qlike | 0.0504 | 0.0039 |
| linear | muon | dfl | 0.1077 | 0.0173 |
| linear | muon | mse | 0.0078 | 0.0001 |
| linear | muon | pairwise | 0.0962 | 0.0139 |
| linear | muon | qlike | 0.0307 | 0.0015 |
| linear | sgd | dfl | 0.0875 | 0.0117 |
| linear | sgd | mse | 0.0072 | 0.0001 |
| linear | sgd | pairwise | 0.0970 | 0.0142 |
| linear | sgd | qlike | 0.2809 | 0.1067 |
| linear | sgdm | dfl | 0.0873 | 0.0116 |
| linear | sgdm | mse | 0.0123 | 0.0003 |
| linear | sgdm | pairwise | 0.0974 | 0.0143 |
| linear | sgdm | qlike | 0.0371 | 0.0021 |
| mlp | adamw | dfl | 0.1148 | 0.0161 |
| mlp | adamw | mse | 0.0518 | 0.0048 |
| mlp | adamw | pairwise | 0.1099 | 0.0167 |
| mlp | adamw | qlike | 0.0874 | 0.0127 |
| mlp | muon | dfl | 0.1238 | 0.0191 |
| mlp | muon | mse | 0.0652 | 0.0064 |
| mlp | muon | pairwise | 0.1155 | 0.0185 |
| mlp | muon | qlike | 0.1063 | 0.0162 |
| mlp | sgd | dfl | 0.1126 | 0.0158 |
| mlp | sgd | mse | 0.0669 | 0.0067 |
| mlp | sgd | pairwise | 0.1087 | 0.0164 |
| mlp | sgd | qlike | 0.0920 | 0.0130 |
| mlp | sgdm | dfl | 0.1109 | 0.0149 |
| mlp | sgdm | mse | 0.0545 | 0.0052 |
| mlp | sgdm | pairwise | 0.1077 | 0.0163 |
| mlp | sgdm | qlike | 0.0995 | 0.0137 |
