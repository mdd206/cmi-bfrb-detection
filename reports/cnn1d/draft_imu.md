# Base

Log: `outputs/cnn1d/base_20261130_133505.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,6869 ± 0,0097 | 0,9474 | 0,4264 | 0,8457 |
| 0 | 0,6847 ± 0,0081 | 0,9471 | 0,4223 | 0,8570 |
| 1 | 0,6917 ± 0,0114 | 0,9502 | 0,4333 | 0,8473 |
| Trung bình 3 seed | 0,6878 | 0,9482 | 0,4273 | |

## Seed 42

- Val loss min: epoch có val loss thấp nhất.
- Giữ lại: epoch có val score cao nhất (mô hình được lấy lại ở epoch này).
- Dừng học: epoch cuối cùng được chạy (giữ lại + 20).

| Fold | Mốc | Epoch | Train loss | Train score | Val loss | Val score |
|---|---|---|---|---|---|---|
| 0 | Val loss min | 28 | 1,0666 | 0,7412 | 1,6600 | 0,6558 |
| 0 | Giữ lại | 51 | 0,7730 | 0,8106 | 1,8187 | 0,6726 |
| 0 | Dừng học | 71 | 0,5807 | 0,8604 | 2,0739 | 0,6665 |
| 1 | Val loss min | 27 | 1,1402 | 0,7312 | 1,3952 | 0,6714 |
| 1 | Giữ lại | 80 | 0,4817 | 0,8976 | 1,7582 | 0,6980 |
| 1 | Dừng học | 100 | 0,3213 | 0,9358 | 2,2392 | 0,6844 |
| 2 | Val loss min | 34 | 1,0211 | 0,7506 | 1,4419 | 0,6761 |
| 2 | Giữ lại | 57 | 0,7623 | 0,8166 | 1,5271 | 0,6934 |
| 2 | Dừng học | 77 | 0,5442 | 0,8738 | 1,7787 | 0,6808 |
| 3 | Val loss min | 30 | 1,0624 | 0,7256 | 1,5733 | 0,6604 |
| 3 | Giữ lại | 82 | 0,4175 | 0,9084 | 2,2717 | 0,6845 |
| 3 | Dừng học | 102 | 0,3069 | 0,9361 | 2,7228 | 0,6793 |
| 4 | Val loss min | 31 | 1,0615 | 0,7476 | 1,4717 | 0,6627 |
| 4 | Giữ lại | 49 | 0,8380 | 0,7953 | 1,5283 | 0,6860 |
| 4 | Dừng học | 69 | 0,6172 | 0,8505 | 1,7546 | 0,6852 |

# Base + dropout 0,3

Log: `outputs/cnn1d/base_drop0.3_20261130_152350.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7057 ± 0,0121 | 0,9554 | 0,4560 | 0,8007 |
| 0 | 0,7075 ± 0,0071 | 0,9548 | 0,4601 | 0,8333 |
| 1 | 0,7132 ± 0,0131 | 0,9572 | 0,4692 | 0,8193 |
| Trung bình 3 seed | 0,7088 | 0,9558 | 0,4618 | |

## Seed 42

| Fold | Mốc | Epoch | Train loss | Train score | Val loss | Val score |
|---|---|---|---|---|---|---|
| 0 | Val loss min | 82 | 0,8500 | 0,8049 | 1,4346 | 0,6886 |
| 0 | Giữ lại | 105 | 0,7541 | 0,8276 | 1,4668 | 0,6970 |
| 0 | Dừng học | 125 | 0,7031 | 0,8404 | 1,4976 | 0,6875 |
| 1 | Val loss min | 94 | 0,8336 | 0,8128 | 1,2255 | 0,6848 |
| 1 | Giữ lại | 78 | 0,9026 | 0,7924 | 1,2276 | 0,7005 |
| 1 | Dừng học | 98 | 0,8187 | 0,8146 | 1,2521 | 0,6935 |
| 2 | Val loss min | 102 | 0,7977 | 0,8182 | 1,2326 | 0,7165 |
| 2 | Giữ lại | 93 | 0,8289 | 0,8117 | 1,2531 | 0,7262 |
| 2 | Dừng học | 113 | 0,7584 | 0,8178 | 1,2528 | 0,7050 |
| 3 | Val loss min | 72 | 0,9173 | 0,7866 | 1,4297 | 0,6972 |
| 3 | Giữ lại | 58 | 1,0052 | 0,7593 | 1,4418 | 0,6979 |
| 3 | Dừng học | 78 | 0,8766 | 0,7910 | 1,4659 | 0,6932 |
| 4 | Val loss min | 111 | 0,7707 | 0,8240 | 1,2706 | 0,6943 |
| 4 | Giữ lại | 97 | 0,8156 | 0,8126 | 1,2856 | 0,7070 |
| 4 | Dừng học | 117 | 0,7473 | 0,8286 | 1,3004 | 0,7035 |

## Confusion matrix (OOF ensemble 3 seed)

OOF ensemble 3 seed: score 0,7209 (binary 0,9581, macro 0,4838)

![Confusion matrix base + dropout 0,3](figures/base_drop0.3_oof_ensemble3.png)

![Confusion matrix base + dropout 0,3 (nhãn tiếng Việt)](figures/base_drop0.3_oof_ensemble3_vi.png)

# Base + dropout 0,3 + grav

Log: `outputs/cnn1d/base_drop0.3_grav_20261130_162257.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7154 ± 0,0135 | 0,9561 | 0,4747 | 0,8156 |
| 0 | 0,7071 ± 0,0102 | 0,9579 | 0,4563 | 0,8096 |
| 1 | 0,7064 ± 0,0090 | 0,9592 | 0,4536 | 0,8065 |
| Trung bình 3 seed | 0,7096 | 0,9578 | 0,4615 | |

# Base + dropout 0,3 + grav + angvel

Log: `outputs/cnn1d/base_drop0.3_grav_angvel_20261130_163612.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7543 ± 0,0073 | 0,9754 | 0,5331 | 0,8489 |
| 0 | 0,7535 ± 0,0082 | 0,9715 | 0,5356 | 0,8662 |
| 1 | 0,7510 ± 0,0110 | 0,9694 | 0,5325 | 0,8558 |
| Trung bình 3 seed | 0,7529 | 0,9721 | 0,5338 | |

# Base + dropout 0,3 + grav + angvel + acc gốc

Log: `outputs/cnn1d/bdga_acc_20261130_165348.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7538 ± 0,0096 | 0,9719 | 0,5358 | 0,8688 |
| 0 | 0,7484 ± 0,0104 | 0,9711 | 0,5257 | 0,8598 |
| 1 | 0,7554 ± 0,0106 | 0,9721 | 0,5387 | 0,8696 |
| Trung bình 3 seed | 0,7525 | 0,9717 | 0,5334 | |

Quyết định: Bỏ

# Base + dropout 0,3 + grav + angvel + lin_acc_mag

Log: `outputs/cnn1d/bdga_linmag_20261130_171553.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7574 ± 0,0129 | 0,9762 | 0,5387 | 0,8719 |
| 0 | 0,7516 ± 0,0137 | 0,9705 | 0,5328 | 0,8542 |
| 1 | 0,7502 ± 0,0054 | 0,9734 | 0,5270 | 0,8402 |
| Trung bình 3 seed | 0,7531 | 0,9734 | 0,5328 | |

Quyết định: Bỏ

# Base + dropout 0,3 + grav + angvel + jerk

Log: `outputs/cnn1d/bdga_jerk_20261130_173557.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7598 ± 0,0110 | 0,9706 | 0,5490 | 0,8738 |
| 0 | 0,7561 ± 0,0085 | 0,9723 | 0,5399 | 0,8709 |
| 1 | 0,7577 ± 0,0088 | 0,9721 | 0,5433 | 0,8541 |
| Trung bình 3 seed | 0,7579 | 0,9716 | 0,5441 | |

Quyết định: Giữ

# Base + dropout 0,3 + grav + angvel + jerk + sửa dấu quaternion

Log: `outputs/cnn1d/bdgaj_quatsign_20261130_232622.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7572 ± 0,0157 | 0,9706 | 0,5439 | 0,8545 |
| 0 | 0,7466 ± 0,0146 | 0,9679 | 0,5252 | 0,8626 |
| 1 | 0,7581 ± 0,0116 | 0,9707 | 0,5455 | 0,8721 |
| Trung bình 3 seed | 0,7540 | 0,9697 | 0,5382 | |

Quyết định: Bỏ

# Base + dropout 0,3 + grav + angvel + jerk, bỏ rot

Log: `outputs/cnn1d/bdgaj_norot_20261130_234626.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7637 ± 0,0152 | 0,9733 | 0,5541 | 0,8589 |
| 0 | 0,7592 ± 0,0077 | 0,9714 | 0,5469 | 0,8563 |
| 1 | 0,7638 ± 0,0071 | 0,9739 | 0,5537 | 0,8512 |
| Trung bình 3 seed | 0,7622 | 0,9729 | 0,5516 | |

Quyết định: Giữ

## Confusion matrix (OOF ensemble 3 seed)

OOF ensemble 3 seed: score 0,7681 (binary 0,9742, macro 0,5620)

![Confusion matrix bỏ rot](figures/bdgaj_norot_oof_ensemble3.png)

![Confusion matrix bỏ rot (nhãn tiếng Việt)](figures/bdgaj_norot_oof_ensemble3_vi.png)

## Learning curve (seed 42)

![Learning curve bỏ rot, seed 42](figures/bdgaj_norot_learning_curve_seed42.png)

# Bỏ rot + rộng hơn [64, 128, 256]

Log: `outputs/cnn1d/bdgaj_norot_wide_20261201_003504.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7716 ± 0,0091 | 0,9743 | 0,5689 | 0,9285 |
| 0 | 0,7703 ± 0,0099 | 0,9744 | 0,5662 | 0,9115 |
| 1 | 0,7748 ± 0,0093 | 0,9751 | 0,5744 | 0,9289 |
| Trung bình 3 seed | 0,7722 | 0,9746 | 0,5699 | |

Quyết định: Giữ

# Rộng hơn + masked pooling

Log: `outputs/cnn1d/bdgaj_norot_wide_masked_20261201_005302.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7713 ± 0,0055 | 0,9732 | 0,5695 | 0,9290 |
| 0 | 0,7723 ± 0,0104 | 0,9756 | 0,5690 | 0,9360 |
| 1 | 0,7700 ± 0,0075 | 0,9731 | 0,5669 | 0,9312 |
| Trung bình 3 seed | 0,7712 | 0,9740 | 0,5685 | |

Quyết định: Bỏ

# Rộng hơn + kernel 3

Log: `outputs/cnn1d/bdgaj_norot_wide_k3_20261201_010820.log`

## Điểm Cross Validation của mỗi seed

| Seed | CV val (trung bình 5 fold) | Binary F1 | Macro F1 | Train score |
|---|---|---|---|---|
| 42 | 0,7711 ± 0,0081 | 0,9711 | 0,5711 | 0,8927 |
| 0 | 0,7691 ± 0,0151 | 0,9725 | 0,5658 | 0,8967 |
| 1 | 0,7729 ± 0,0106 | 0,9716 | 0,5742 | 0,9048 |
| Trung bình 3 seed | 0,7711 | 0,9717 | 0,5704 | |

Quyết định: Bỏ
