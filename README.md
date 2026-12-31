## syn2real 探索
尝试做已有数据集迁移下的合成数据zero shot或合成数据增强。在合成数据之外主要采用域随机化。
希望能用合成数据省去人工标注成本，用合成真值避免标注误差，减少ood,应对难以采集数据的corner case……

到现在来看做纯合成或迁移可能还是要先有大一点的模型然后蒸馏之类的，纯合成去手动拟合域什么的还是太难了
## current state

<!-- BEGIN_LATEST_LOG -->

### 2027-01-01：`SimRealMix_GKD_MuSGD` 与 `PlanA3f_DomCov_Pretrain_8000_MuSGD` 完结对照

#### 3. 可视化汇总

![SimRealMix_GKD vs DomCov loss curves & benchmarks](results/figures/13_simreal_gkd_vs_domcov_curves.png)

![Open-source apples-to-apples & NNCF INT8 PTQ](results/figures/14_opensource_and_quant_bench.png)

#### 2. 实拍视频 `gray_bench_3way`（`conf=0.50` / `0.25`）

| 模型 | `raw1` 灰板 (`err / flip`, `c=0.50`) | `raw1 jit` (`px / @640`) | `raw2` 灰板 (`err / flip`, `c=0.50`) | `szu_blue` (`det_f / n / err`, `c=0.50`) | `szu_blue jit` (`px / @640`) | `szu_blue err` (`c=0.25`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PlanA3f_8000`** | `5.22% / 7.90%` | `2.39 / 1.06` | **`0.00% / 0.00%`** | `394/400 / 661 / 0.45%` | `0.23 / 0.23` | `3.12%` (`G=28`) |
| `DomCov_Pretrain_8000` | **`2.31% / 2.48%`** | `2.85 / 1.27` | `0.63% / 2.11%` | `393/400 / 641 / 0.47%` | `0.32 / 0.32` | `10.06%` (`G=80`) |
| **`SimRealMix_GKD_MuSGD`** | **`17.73% / 22.44%`** (`R=5,B=84,G=413`) | **`1.94 / 0.86`** | **`6.91% / 12.41%`** (`R=0,B=13,G=175`) | **`400/400 / 697 / 0.00%`** | **`0.16 / 0.16`** | **`0.00%`** (`956/956`) |

<!-- END_LATEST_LOG -->

