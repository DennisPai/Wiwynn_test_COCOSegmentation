# COCO Animal Eye Metrology — 執行報告

**執行時間**：2026-05-25 01:53:19
**量測單位**：px

## 整體摘要

| 項目 | 數值 |
|---|---|
| 處理圖片數 | 8 |
| 偵測動物總數 | 54 |
| Haar cascade 偵測 | 0 |
| Heuristic fallback | 54 |
| Fallback 比例 | 100.0% |
| 解剖學驗證通過 | 54 / 54 |
| 解剖學通過率 | 100.0% |

## 逐圖量測結果

### 000000060363.jpg

- 偵測動物數：0
- 眼睛偵測結果：0 隻

### 000000125072.jpg

- 偵測動物數：8
- 眼睛偵測結果：8 隻

**動物偵測**

| 序號 | 類別 | 信心 | 方法 |
|---|---|---|---|
| 0 | cow | 0.85 | heuristic |
| 1 | cow | 0.81 | heuristic |
| 2 | cow | 0.80 | heuristic |
| 3 | cow | 0.76 | heuristic |
| 4 | cow | 0.66 | heuristic |
| 5 | cow | 0.47 | heuristic |
| 6 | cow | 0.30 | heuristic |
| 7 | cow | 0.28 | heuristic |

**雙眼距離（同一動物）**

| 動物 | 類別 | 距離（px） | 左眼方法 | 右眼方法 | 左眼信心 | 右眼信心 |
|---|---|---|---|---|---|---|
| #0 | cow | 8.24 | heuristic | heuristic | 0.35 | 0.35 |
| #1 | cow | 9.21 | heuristic | heuristic | 0.35 | 0.35 |
| #2 | cow | 5.29 | heuristic | heuristic | 0.35 | 0.35 |
| #3 | cow | 6.42 | heuristic | heuristic | 0.35 | 0.35 |
| #4 | cow | 4.70 | heuristic | heuristic | 0.35 | 0.35 |
| #5 | cow | 8.40 | heuristic | heuristic | 0.35 | 0.35 |
| #6 | cow | 5.16 | heuristic | heuristic | 0.35 | 0.35 |
| #7 | cow | 9.08 | heuristic | heuristic | 0.35 | 0.35 |

**跨動物右眼距離**

| 動物 i | 動物 j | 距離（px） |
|---|---|---|
| #0 (cow) | #1 (cow) | 41.42 |
| #0 (cow) | #2 (cow) | 143.89 |
| #0 (cow) | #3 (cow) | 51.19 |
| #0 (cow) | #4 (cow) | 101.58 |
| #0 (cow) | #5 (cow) | 174.99 |
| #0 (cow) | #6 (cow) | 50.87 |
| #0 (cow) | #7 (cow) | 25.61 |
| #1 (cow) | #2 (cow) | 185.19 |
| #1 (cow) | #3 (cow) | 92.55 |
| #1 (cow) | #4 (cow) | 142.93 |
| #1 (cow) | #5 (cow) | 216.34 |
| #1 (cow) | #6 (cow) | 11.08 |
| #1 (cow) | #7 (cow) | 66.96 |
| #2 (cow) | #3 (cow) | 92.72 |
| #2 (cow) | #4 (cow) | 42.38 |
| #2 (cow) | #5 (cow) | 31.37 |
| #2 (cow) | #6 (cow) | 193.90 |
| #2 (cow) | #7 (cow) | 118.29 |
| #3 (cow) | #4 (cow) | 50.40 |
| #3 (cow) | #5 (cow) | 123.80 |
| #3 (cow) | #6 (cow) | 101.56 |
| #3 (cow) | #7 (cow) | 25.59 |
| #4 (cow) | #5 (cow) | 73.41 |
| #4 (cow) | #6 (cow) | 151.81 |
| #4 (cow) | #7 (cow) | 75.99 |
| #5 (cow) | #6 (cow) | 225.16 |
| #5 (cow) | #7 (cow) | 149.39 |
| #6 (cow) | #7 (cow) | 76.07 |

**解剖學驗證**

| 動物 | 解剖學 | 對稱性 | 整體通過 |
|---|---|---|---|
| #0 | ✓ | ✓ | ✓ |
| #1 | ✓ | ✓ | ✓ |
| #2 | ✓ | ✓ | ✓ |
| #3 | ✓ | ✓ | ✓ |
| #4 | ✓ | ✓ | ✓ |
| #5 | ✓ | ✓ | ✓ |
| #6 | ✓ | ✓ | ✓ |
| #7 | ✓ | ✓ | ✓ |

### 000000209613.jpg

- 偵測動物數：9
- 眼睛偵測結果：9 隻

**動物偵測**

| 序號 | 類別 | 信心 | 方法 |
|---|---|---|---|
| 0 | sheep | 0.94 | heuristic |
| 1 | sheep | 0.93 | heuristic |
| 2 | sheep | 0.92 | heuristic |
| 3 | sheep | 0.91 | heuristic |
| 4 | sheep | 0.78 | heuristic |
| 5 | sheep | 0.77 | heuristic |
| 6 | sheep | 0.76 | heuristic |
| 7 | sheep | 0.32 | heuristic |
| 8 | dog | 0.30 | heuristic |

**雙眼距離（同一動物）**

| 動物 | 類別 | 距離（px） | 左眼方法 | 右眼方法 | 左眼信心 | 右眼信心 |
|---|---|---|---|---|---|---|
| #0 | sheep | 38.83 | heuristic | heuristic | 0.35 | 0.35 |
| #1 | sheep | 24.06 | heuristic | heuristic | 0.35 | 0.35 |
| #2 | sheep | 40.03 | heuristic | heuristic | 0.35 | 0.35 |
| #3 | sheep | 33.59 | heuristic | heuristic | 0.35 | 0.35 |
| #4 | sheep | 17.05 | heuristic | heuristic | 0.35 | 0.35 |
| #5 | sheep | 37.11 | heuristic | heuristic | 0.35 | 0.35 |
| #6 | sheep | 9.76 | heuristic | heuristic | 0.35 | 0.35 |
| #7 | sheep | 11.08 | heuristic | heuristic | 0.35 | 0.35 |
| #8 | dog | 11.17 | heuristic | heuristic | 0.35 | 0.35 |

**跨動物右眼距離**

| 動物 i | 動物 j | 距離（px） |
|---|---|---|
| #0 (sheep) | #1 (sheep) | 285.98 |
| #0 (sheep) | #2 (sheep) | 147.62 |
| #0 (sheep) | #3 (sheep) | 93.86 |
| #0 (sheep) | #4 (sheep) | 211.15 |
| #0 (sheep) | #5 (sheep) | 194.08 |
| #0 (sheep) | #6 (sheep) | 200.71 |
| #0 (sheep) | #7 (sheep) | 236.99 |
| #0 (sheep) | #8 (dog) | 236.78 |
| #1 (sheep) | #2 (sheep) | 138.42 |
| #1 (sheep) | #3 (sheep) | 192.48 |
| #1 (sheep) | #4 (sheep) | 496.81 |
| #1 (sheep) | #5 (sheep) | 94.16 |
| #1 (sheep) | #6 (sheep) | 138.90 |
| #1 (sheep) | #7 (sheep) | 116.45 |
| #1 (sheep) | #8 (dog) | 116.48 |
| #2 (sheep) | #3 (sheep) | 54.84 |
| #2 (sheep) | #4 (sheep) | 358.40 |
| #2 (sheep) | #5 (sheep) | 49.90 |
| #2 (sheep) | #6 (sheep) | 97.85 |
| #2 (sheep) | #7 (sheep) | 119.70 |
| #2 (sheep) | #8 (dog) | 119.52 |
| #3 (sheep) | #4 (sheep) | 305.01 |
| #3 (sheep) | #5 (sheep) | 100.24 |
| #3 (sheep) | #6 (sheep) | 119.36 |
| #3 (sheep) | #7 (sheep) | 151.61 |
| #3 (sheep) | #8 (dog) | 151.40 |
| #4 (sheep) | #5 (sheep) | 405.22 |
| #4 (sheep) | #6 (sheep) | 404.06 |
| #4 (sheep) | #7 (sheep) | 441.82 |
| #4 (sheep) | #8 (dog) | 441.61 |
| #5 (sheep) | #6 (sheep) | 73.81 |
| #5 (sheep) | #7 (sheep) | 80.96 |
| #5 (sheep) | #8 (dog) | 80.81 |
| #6 (sheep) | #7 (sheep) | 38.08 |
| #6 (sheep) | #8 (dog) | 37.89 |
| #7 (sheep) | #8 (dog) | 0.21 |

**解剖學驗證**

| 動物 | 解剖學 | 對稱性 | 整體通過 |
|---|---|---|---|
| #0 | ✓ | ✓ | ✓ |
| #1 | ✓ | ✓ | ✓ |
| #2 | ✓ | ✓ | ✓ |
| #3 | ✓ | ✓ | ✓ |
| #4 | ✓ | ✓ | ✓ |
| #5 | ✓ | ✓ | ✓ |
| #6 | ✓ | ✓ | ✓ |
| #7 | ✓ | ✓ | ✓ |
| #8 | ✓ | ✓ | ✓ |

### 000000269113.jpg

- 偵測動物數：3
- 眼睛偵測結果：3 隻

**動物偵測**

| 序號 | 類別 | 信心 | 方法 |
|---|---|---|---|
| 0 | dog | 0.96 | heuristic |
| 1 | dog | 0.96 | heuristic |
| 2 | dog | 0.95 | heuristic |

**雙眼距離（同一動物）**

| 動物 | 類別 | 距離（px） | 左眼方法 | 右眼方法 | 左眼信心 | 右眼信心 |
|---|---|---|---|---|---|---|
| #0 | dog | 58.87 | heuristic | heuristic | 0.35 | 0.35 |
| #1 | dog | 45.99 | heuristic | heuristic | 0.35 | 0.35 |
| #2 | dog | 32.39 | heuristic | heuristic | 0.35 | 0.35 |

**跨動物右眼距離**

| 動物 i | 動物 j | 距離（px） |
|---|---|---|
| #0 (dog) | #1 (dog) | 435.64 |
| #0 (dog) | #2 (dog) | 194.90 |
| #1 (dog) | #2 (dog) | 248.21 |

**解剖學驗證**

| 動物 | 解剖學 | 對稱性 | 整體通過 |
|---|---|---|---|
| #0 | ✓ | ✓ | ✓ |
| #1 | ✓ | ✓ | ✓ |
| #2 | ✓ | ✓ | ✓ |

### 000000372819.jpg

- 偵測動物數：4
- 眼睛偵測結果：4 隻

**動物偵測**

| 序號 | 類別 | 信心 | 方法 |
|---|---|---|---|
| 0 | dog | 0.91 | heuristic |
| 1 | dog | 0.90 | heuristic |
| 2 | dog | 0.90 | heuristic |
| 3 | dog | 0.85 | heuristic |

**雙眼距離（同一動物）**

| 動物 | 類別 | 距離（px） | 左眼方法 | 右眼方法 | 左眼信心 | 右眼信心 |
|---|---|---|---|---|---|---|
| #0 | dog | 14.18 | heuristic | heuristic | 0.35 | 0.35 |
| #1 | dog | 12.86 | heuristic | heuristic | 0.35 | 0.35 |
| #2 | dog | 19.25 | heuristic | heuristic | 0.35 | 0.35 |
| #3 | dog | 11.70 | heuristic | heuristic | 0.35 | 0.35 |

**跨動物右眼距離**

| 動物 i | 動物 j | 距離（px） |
|---|---|---|
| #0 (dog) | #1 (dog) | 206.85 |
| #0 (dog) | #2 (dog) | 89.38 |
| #0 (dog) | #3 (dog) | 59.47 |
| #1 (dog) | #2 (dog) | 202.95 |
| #1 (dog) | #3 (dog) | 172.72 |
| #2 (dog) | #3 (dog) | 131.52 |

**解剖學驗證**

| 動物 | 解剖學 | 對稱性 | 整體通過 |
|---|---|---|---|
| #0 | ✓ | ✓ | ✓ |
| #1 | ✓ | ✓ | ✓ |
| #2 | ✓ | ✓ | ✓ |
| #3 | ✓ | ✓ | ✓ |

### 000000419201.jpg

- 偵測動物數：6
- 眼睛偵測結果：6 隻

**動物偵測**

| 序號 | 類別 | 信心 | 方法 |
|---|---|---|---|
| 0 | bird | 0.84 | heuristic |
| 1 | bird | 0.73 | heuristic |
| 2 | bird | 0.72 | heuristic |
| 3 | zebra | 0.52 | heuristic |
| 4 | bird | 0.40 | heuristic |
| 5 | bird | 0.36 | heuristic |

**雙眼距離（同一動物）**

| 動物 | 類別 | 距離（px） | 左眼方法 | 右眼方法 | 左眼信心 | 右眼信心 |
|---|---|---|---|---|---|---|
| #0 | bird | 9.49 | heuristic | heuristic | 0.35 | 0.35 |
| #1 | bird | 7.96 | heuristic | heuristic | 0.35 | 0.35 |
| #2 | bird | 7.42 | heuristic | heuristic | 0.35 | 0.35 |
| #3 | zebra | 16.88 | heuristic | heuristic | 0.35 | 0.35 |
| #4 | bird | 6.56 | heuristic | heuristic | 0.35 | 0.35 |
| #5 | bird | 7.61 | heuristic | heuristic | 0.35 | 0.35 |

**跨動物右眼距離**

| 動物 i | 動物 j | 距離（px） |
|---|---|---|
| #0 (bird) | #1 (bird) | 146.25 |
| #0 (bird) | #2 (bird) | 140.07 |
| #0 (bird) | #3 (zebra) | 227.06 |
| #0 (bird) | #4 (bird) | 128.01 |
| #0 (bird) | #5 (bird) | 128.71 |
| #1 (bird) | #2 (bird) | 59.69 |
| #1 (bird) | #3 (zebra) | 106.03 |
| #1 (bird) | #4 (bird) | 88.03 |
| #1 (bird) | #5 (bird) | 51.01 |
| #2 (bird) | #3 (zebra) | 87.26 |
| #2 (bird) | #4 (bird) | 135.70 |
| #2 (bird) | #5 (bird) | 101.33 |
| #3 (zebra) | #4 (bird) | 193.60 |
| #3 (zebra) | #5 (bird) | 156.72 |
| #4 (bird) | #5 (bird) | 37.02 |

**解剖學驗證**

| 動物 | 解剖學 | 對稱性 | 整體通過 |
|---|---|---|---|
| #0 | ✓ | ✓ | ✓ |
| #1 | ✓ | ✓ | ✓ |
| #2 | ✓ | ✓ | ✓ |
| #3 | ✓ | ✓ | ✓ |
| #4 | ✓ | ✓ | ✓ |
| #5 | ✓ | ✓ | ✓ |

### 000000434247.jpg

- 偵測動物數：9
- 眼睛偵測結果：9 隻

**動物偵測**

| 序號 | 類別 | 信心 | 方法 |
|---|---|---|---|
| 0 | horse | 0.88 | heuristic |
| 1 | horse | 0.87 | heuristic |
| 2 | horse | 0.80 | heuristic |
| 3 | horse | 0.79 | heuristic |
| 4 | horse | 0.72 | heuristic |
| 5 | horse | 0.58 | heuristic |
| 6 | bird | 0.43 | heuristic |
| 7 | horse | 0.35 | heuristic |
| 8 | bird | 0.29 | heuristic |

**雙眼距離（同一動物）**

| 動物 | 類別 | 距離（px） | 左眼方法 | 右眼方法 | 左眼信心 | 右眼信心 |
|---|---|---|---|---|---|---|
| #0 | horse | 13.03 | heuristic | heuristic | 0.35 | 0.35 |
| #1 | horse | 14.88 | heuristic | heuristic | 0.35 | 0.35 |
| #2 | horse | 8.49 | heuristic | heuristic | 0.35 | 0.35 |
| #3 | horse | 6.53 | heuristic | heuristic | 0.35 | 0.35 |
| #4 | horse | 6.13 | heuristic | heuristic | 0.35 | 0.35 |
| #5 | horse | 6.76 | heuristic | heuristic | 0.35 | 0.35 |
| #6 | bird | 2.57 | heuristic | heuristic | 0.35 | 0.35 |
| #7 | horse | 7.68 | heuristic | heuristic | 0.35 | 0.35 |
| #8 | bird | 3.02 | heuristic | heuristic | 0.35 | 0.35 |

**跨動物右眼距離**

| 動物 i | 動物 j | 距離（px） |
|---|---|---|
| #0 (horse) | #1 (horse) | 100.92 |
| #0 (horse) | #2 (horse) | 225.36 |
| #0 (horse) | #3 (horse) | 382.76 |
| #0 (horse) | #4 (horse) | 410.39 |
| #0 (horse) | #5 (horse) | 258.23 |
| #0 (horse) | #6 (bird) | 128.49 |
| #0 (horse) | #7 (horse) | 260.94 |
| #0 (horse) | #8 (bird) | 313.41 |
| #1 (horse) | #2 (horse) | 326.27 |
| #1 (horse) | #3 (horse) | 483.68 |
| #1 (horse) | #4 (horse) | 511.30 |
| #1 (horse) | #5 (horse) | 359.15 |
| #1 (horse) | #6 (bird) | 227.31 |
| #1 (horse) | #7 (horse) | 361.86 |
| #1 (horse) | #8 (bird) | 413.65 |
| #2 (horse) | #3 (horse) | 157.42 |
| #2 (horse) | #4 (horse) | 185.09 |
| #2 (horse) | #5 (horse) | 33.26 |
| #2 (horse) | #6 (bird) | 106.84 |
| #2 (horse) | #7 (horse) | 35.66 |
| #2 (horse) | #8 (bird) | 94.24 |
| #3 (horse) | #4 (horse) | 27.77 |
| #3 (horse) | #5 (horse) | 124.59 |
| #3 (horse) | #6 (bird) | 261.38 |
| #3 (horse) | #7 (horse) | 121.83 |
| #3 (horse) | #8 (bird) | 83.56 |
| #4 (horse) | #5 (horse) | 152.16 |
| #4 (horse) | #6 (bird) | 289.15 |
| #4 (horse) | #7 (horse) | 149.46 |
| #4 (horse) | #8 (bird) | 109.51 |
| #5 (horse) | #6 (bird) | 139.78 |
| #5 (horse) | #7 (horse) | 3.97 |
| #5 (horse) | #8 (bird) | 69.26 |
| #6 (bird) | #7 (horse) | 141.66 |
| #6 (bird) | #8 (bird) | 187.01 |
| #7 (horse) | #8 (bird) | 65.31 |

**解剖學驗證**

| 動物 | 解剖學 | 對稱性 | 整體通過 |
|---|---|---|---|
| #0 | ✓ | ✓ | ✓ |
| #1 | ✓ | ✓ | ✓ |
| #2 | ✓ | ✓ | ✓ |
| #3 | ✓ | ✓ | ✓ |
| #4 | ✓ | ✓ | ✓ |
| #5 | ✓ | ✓ | ✓ |
| #6 | ✓ | ✓ | ✓ |
| #7 | ✓ | ✓ | ✓ |
| #8 | ✓ | ✓ | ✓ |

### 000000534394.jpg

- 偵測動物數：15
- 眼睛偵測結果：15 隻

**動物偵測**

| 序號 | 類別 | 信心 | 方法 |
|---|---|---|---|
| 0 | sheep | 0.88 | heuristic |
| 1 | sheep | 0.87 | heuristic |
| 2 | sheep | 0.85 | heuristic |
| 3 | sheep | 0.84 | heuristic |
| 4 | sheep | 0.77 | heuristic |
| 5 | sheep | 0.73 | heuristic |
| 6 | sheep | 0.72 | heuristic |
| 7 | sheep | 0.69 | heuristic |
| 8 | sheep | 0.67 | heuristic |
| 9 | sheep | 0.65 | heuristic |
| 10 | sheep | 0.65 | heuristic |
| 11 | sheep | 0.61 | heuristic |
| 12 | sheep | 0.57 | heuristic |
| 13 | sheep | 0.34 | heuristic |
| 14 | sheep | 0.30 | heuristic |

**雙眼距離（同一動物）**

| 動物 | 類別 | 距離（px） | 左眼方法 | 右眼方法 | 左眼信心 | 右眼信心 |
|---|---|---|---|---|---|---|
| #0 | sheep | 24.71 | heuristic | heuristic | 0.35 | 0.35 |
| #1 | sheep | 16.97 | heuristic | heuristic | 0.35 | 0.35 |
| #2 | sheep | 17.17 | heuristic | heuristic | 0.35 | 0.35 |
| #3 | sheep | 21.91 | heuristic | heuristic | 0.35 | 0.35 |
| #4 | sheep | 10.99 | heuristic | heuristic | 0.35 | 0.35 |
| #5 | sheep | 17.16 | heuristic | heuristic | 0.35 | 0.35 |
| #6 | sheep | 16.18 | heuristic | heuristic | 0.35 | 0.35 |
| #7 | sheep | 13.26 | heuristic | heuristic | 0.35 | 0.35 |
| #8 | sheep | 21.69 | heuristic | heuristic | 0.35 | 0.35 |
| #9 | sheep | 18.60 | heuristic | heuristic | 0.35 | 0.35 |
| #10 | sheep | 15.59 | heuristic | heuristic | 0.35 | 0.35 |
| #11 | sheep | 10.05 | heuristic | heuristic | 0.35 | 0.35 |
| #12 | sheep | 17.21 | heuristic | heuristic | 0.35 | 0.35 |
| #13 | sheep | 9.35 | heuristic | heuristic | 0.35 | 0.35 |
| #14 | sheep | 11.81 | heuristic | heuristic | 0.35 | 0.35 |

**跨動物右眼距離**

| 動物 i | 動物 j | 距離（px） |
|---|---|---|
| #0 (sheep) | #1 (sheep) | 169.77 |
| #0 (sheep) | #2 (sheep) | 233.96 |
| #0 (sheep) | #3 (sheep) | 76.39 |
| #0 (sheep) | #4 (sheep) | 197.57 |
| #0 (sheep) | #5 (sheep) | 122.84 |
| #0 (sheep) | #6 (sheep) | 29.07 |
| #0 (sheep) | #7 (sheep) | 172.28 |
| #0 (sheep) | #8 (sheep) | 136.88 |
| #0 (sheep) | #9 (sheep) | 37.36 |
| #0 (sheep) | #10 (sheep) | 62.78 |
| #0 (sheep) | #11 (sheep) | 91.09 |
| #0 (sheep) | #12 (sheep) | 31.94 |
| #0 (sheep) | #13 (sheep) | 208.90 |
| #0 (sheep) | #14 (sheep) | 36.77 |
| #1 (sheep) | #2 (sheep) | 64.29 |
| #1 (sheep) | #3 (sheep) | 245.85 |
| #1 (sheep) | #4 (sheep) | 28.89 |
| #1 (sheep) | #5 (sheep) | 47.22 |
| #1 (sheep) | #6 (sheep) | 147.89 |
| #1 (sheep) | #7 (sheep) | 17.86 |
| #1 (sheep) | #8 (sheep) | 306.16 |
| #1 (sheep) | #9 (sheep) | 200.47 |
| #1 (sheep) | #10 (sheep) | 231.86 |
| #1 (sheep) | #11 (sheep) | 257.44 |
| #1 (sheep) | #12 (sheep) | 138.43 |
| #1 (sheep) | #13 (sheep) | 42.50 |
| #1 (sheep) | #14 (sheep) | 205.42 |
| #2 (sheep) | #3 (sheep) | 309.89 |
| #2 (sheep) | #4 (sheep) | 36.79 |
| #2 (sheep) | #5 (sheep) | 111.17 |
| #2 (sheep) | #6 (sheep) | 211.41 |
| #2 (sheep) | #7 (sheep) | 64.04 |
| #2 (sheep) | #8 (sheep) | 370.09 |
| #2 (sheep) | #9 (sheep) | 263.97 |
| #2 (sheep) | #10 (sheep) | 295.84 |
| #2 (sheep) | #11 (sheep) | 320.88 |
| #2 (sheep) | #12 (sheep) | 202.70 |
| #2 (sheep) | #13 (sheep) | 29.49 |
| #2 (sheep) | #14 (sheep) | 269.39 |
| #3 (sheep) | #4 (sheep) | 273.33 |
| #3 (sheep) | #5 (sheep) | 198.73 |
| #3 (sheep) | #6 (sheep) | 99.36 |
| #3 (sheep) | #7 (sheep) | 247.48 |
| #3 (sheep) | #8 (sheep) | 60.50 |
| #3 (sheep) | #9 (sheep) | 48.88 |
| #3 (sheep) | #10 (sheep) | 14.33 |
| #3 (sheep) | #11 (sheep) | 24.23 |
| #3 (sheep) | #12 (sheep) | 108.27 |
| #3 (sheep) | #13 (sheep) | 284.21 |
| #3 (sheep) | #14 (sheep) | 40.57 |
| #4 (sheep) | #5 (sheep) | 74.74 |
| #4 (sheep) | #6 (sheep) | 174.69 |
| #4 (sheep) | #7 (sheep) | 27.65 |
| #4 (sheep) | #8 (sheep) | 333.46 |
| #4 (sheep) | #9 (sheep) | 227.22 |
| #4 (sheep) | #10 (sheep) | 259.24 |
| #4 (sheep) | #11 (sheep) | 284.11 |
| #4 (sheep) | #12 (sheep) | 166.53 |
| #4 (sheep) | #13 (sheep) | 14.58 |
| #4 (sheep) | #14 (sheep) | 232.80 |
| #5 (sheep) | #6 (sheep) | 100.70 |
| #5 (sheep) | #7 (sheep) | 50.40 |
| #5 (sheep) | #8 (sheep) | 258.99 |
| #5 (sheep) | #9 (sheep) | 153.26 |
| #5 (sheep) | #10 (sheep) | 184.71 |
| #5 (sheep) | #11 (sheep) | 210.24 |
| #5 (sheep) | #12 (sheep) | 91.85 |
| #5 (sheep) | #13 (sheep) | 86.46 |
| #5 (sheep) | #14 (sheep) | 158.26 |
| #6 (sheep) | #7 (sheep) | 148.40 |
| #6 (sheep) | #8 (sheep) | 158.96 |
| #6 (sheep) | #9 (sheep) | 52.58 |
| #6 (sheep) | #10 (sheep) | 85.08 |
| #6 (sheep) | #11 (sheep) | 109.55 |
| #6 (sheep) | #12 (sheep) | 24.87 |
| #6 (sheep) | #13 (sheep) | 185.13 |
| #6 (sheep) | #14 (sheep) | 58.89 |
| #7 (sheep) | #8 (sheep) | 307.35 |
| #7 (sheep) | #9 (sheep) | 200.79 |
| #7 (sheep) | #10 (sheep) | 233.30 |
| #7 (sheep) | #11 (sheep) | 257.54 |
| #7 (sheep) | #12 (sheep) | 141.83 |
| #7 (sheep) | #13 (sheep) | 36.74 |
| #7 (sheep) | #14 (sheep) | 206.91 |
| #8 (sheep) | #9 (sheep) | 106.89 |
| #8 (sheep) | #10 (sheep) | 74.30 |
| #8 (sheep) | #11 (sheep) | 52.24 |
| #8 (sheep) | #12 (sheep) | 168.77 |
| #8 (sheep) | #13 (sheep) | 344.09 |
| #8 (sheep) | #14 (sheep) | 100.74 |
| #9 (sheep) | #10 (sheep) | 34.72 |
| #9 (sheep) | #11 (sheep) | 56.98 |
| #9 (sheep) | #12 (sheep) | 67.22 |
| #9 (sheep) | #13 (sheep) | 237.50 |
| #9 (sheep) | #14 (sheep) | 14.48 |
| #10 (sheep) | #11 (sheep) | 30.96 |
| #10 (sheep) | #12 (sheep) | 94.72 |
| #10 (sheep) | #13 (sheep) | 270.03 |
| #10 (sheep) | #14 (sheep) | 26.45 |
| #11 (sheep) | #12 (sheep) | 122.70 |
| #11 (sheep) | #13 (sheep) | 294.21 |
| #11 (sheep) | #14 (sheep) | 54.44 |
| #12 (sheep) | #13 (sheep) | 178.25 |
| #12 (sheep) | #14 (sheep) | 68.63 |
| #13 (sheep) | #14 (sheep) | 243.64 |

**解剖學驗證**

| 動物 | 解剖學 | 對稱性 | 整體通過 |
|---|---|---|---|
| #0 | ✓ | ✓ | ✓ |
| #1 | ✓ | ✓ | ✓ |
| #2 | ✓ | ✓ | ✓ |
| #3 | ✓ | ✓ | ✓ |
| #4 | ✓ | ✓ | ✓ |
| #5 | ✓ | ✓ | ✓ |
| #6 | ✓ | ✓ | ✓ |
| #7 | ✓ | ✓ | ✓ |
| #8 | ✓ | ✓ | ✓ |
| #9 | ✓ | ✓ | ✓ |
| #10 | ✓ | ✓ | ✓ |
| #11 | ✓ | ✓ | ✓ |
| #12 | ✓ | ✓ | ✓ |
| #13 | ✓ | ✓ | ✓ |
| #14 | ✓ | ✓ | ✓ |

---

## 注意事項

- 量測單位：pixel（除非指定 `--scale-ref`）
- Heuristic fallback 用於 Haar cascade 無法偵測的動物（非貓非狗）
- 解剖學驗證閾值：雙眼距離 < 0.5 × 頭部 bbox 對角線
- 對稱性驗證閾值：左右眼 y 差 < 0.1 × bbox 高度
