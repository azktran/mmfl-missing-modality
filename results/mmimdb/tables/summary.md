# Kết quả (acc, %, trung bình ± độ lệch chuẩn qua seed)


## K2

| Phương pháp | Full | Ảnh-only | Chữ-only | Drop ↓ | Ret ↑ | Gap ↓ | n seed |
|---|---|---|---|---|---|---|---|
| fedavg | 65.8 ± 0.5 | 53.4 ± 0.8 | 56.1 ± 1.3 | 12.5 ± 1.3 | 81.1 ± 1.8 | 14.5 ± 4.1 | 3 |
| adapter | 64.0 ± 0.2 | 55.5 ± 0.1 | 54.6 ± 0.9 | 8.5 ± 0.0 | 86.8 ± 0.0 | 11.0 ± 2.2 | 3 |
| adapter_nodrop | 62.7 ± 0.4 | 54.4 ± 0.2 | 51.1 ± 1.0 | 8.3 ± 0.2 | 86.7 ± 0.3 | 10.3 ± 1.8 | 3 |
| adapter_noadapter | 66.2 ± 0.4 | 55.7 ± 0.2 | 55.9 ± 1.7 | 10.5 ± 0.6 | 84.1 ± 0.8 | 13.1 ± 3.4 | 3 |

## K0

| Phương pháp | Full | Ảnh-only | Chữ-only | Drop ↓ | Ret ↑ | Gap ↓ | n seed |
|---|---|---|---|---|---|---|---|
| fedavg | 66.3 ± 0.1 | 50.7 ± 0.5 | 58.9 ± 0.3 | 15.6 ± 0.5 | 76.4 ± 0.7 | – | 3 |
| adapter | 65.5 ± 0.5 | 54.2 ± 0.3 | 57.4 ± 0.8 | 11.4 ± 0.2 | 82.7 ± 0.2 | – | 3 |

## Chỉnh siêu tham số (chấm trên VALIDATION, K2, seed 0)

| Phương pháp | Ghi đè | Full | Ảnh-only |
|---|---|---|---|
| adapter_p0.1 | eval.on=val | 64.9 | 54.5 |
| adapter | eval.on=val | 64.9 | 54.7 |
| adapter_p0.5 | eval.on=val | 64.8 | 54.7 |
| fedavg | eval.on=val | 64.6 | 51.4 |
| fedavg | eval.on=val train.lr=0.0003 | 55.6 | 46.0 |
| fedavg | eval.on=val train.lr=0.003 | 66.9 | 53.4 |
| adapter | eval.on=val train.lr=0.0003 | 57.7 | 47.7 |
| adapter | eval.on=val train.lr=0.003 | 64.4 | 57.4 |

## RQ2 · Chi phí truyền (K2)

| Phương pháp | Tham số train | MB/round | Round tới 95% | MB tới 95% |
|---|---|---|---|---|
| fedavg | 268,823 | 21.51 ± 0.00 | 16.7 ± 2.1 | 358.4 ± 44.8 |
| adapter | 401,047 | 30.76 ± 0.00 | 12.0 ± 2.6 | 369.1 ± 81.4 |
| adapter_nodrop | 401,047 | 30.76 ± 0.00 | 10.3 ± 2.5 | 317.9 ± 77.4 |
| adapter_noadapter | 268,823 | 21.51 ± 0.00 | 17.7 ± 2.1 | 379.9 ± 44.8 |

## RQ6 · N1

| Phương pháp | Ảnh-only tại T0−1 | Ảnh-only tại T0+1 | Full cuối | Ảnh-only cuối | Số round sau T0 tới 95% | Gap |
|---|---|---|---|---|---|---|
| retrain | 55.0 ± 0.3 | 26.3 ± 3.6 | 64.1 ± 0.5 | 54.9 ± 0.3 | 12.0 ± 1.7 | 10.6 ± 2.5 |
| naive | 54.9 ± 0.7 | 55.7 ± 0.2 | 63.2 ± 0.5 | 55.2 ± 0.1 | 3.3 ± 0.6 | 8.7 ± 2.3 |
| ad_extend | 55.0 ± 0.3 | 55.7 ± 0.2 | 64.2 ± 0.2 | 55.6 ± 0.3 | 6.0 ± 1.0 | 9.6 ± 2.4 |

## RQ6 · N3

| Phương pháp | Ảnh-only tại T0−1 | Ảnh-only tại T0+1 | Full cuối | Ảnh-only cuối | Số round sau T0 tới 95% | Gap |
|---|---|---|---|---|---|---|
| retrain | 55.0 ± 0.3 | 24.0 ± 5.4 | 65.1 ± 0.4 | 54.4 ± 0.1 | 12.0 ± 1.0 | 10.7 ± 1.1 |
| naive | 54.9 ± 0.7 | 55.5 ± 0.3 | 64.7 ± 0.2 | 54.8 ± 0.3 | 4.0 ± 1.0 | 8.8 ± 0.9 |
| ad_extend | 55.0 ± 0.3 | 55.8 ± 0.1 | 65.2 ± 0.2 | 54.8 ± 0.3 | 6.3 ± 0.6 | 10.0 ± 0.9 |
