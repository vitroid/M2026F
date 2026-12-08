# vdWP 方程式に潜む数学的規則性メモ

> **作成日**: 2026-12-08  
> **背景**: MT2011（Matsumoto & Tanaka, *J. Phys. Chem. B* **115**, 8257, 2011）における YK 則と $\Delta\mu_c$ 共面性の発見に続き、vdWP 方程式そのものに潜む追加の数学的構造と、包接水和物の物性・理論への結び付きを検討するための研究メモ。

対象とする vdWP 方程式（第4仮定下）：

$$\Delta\mu_c^{(A)}(\boldsymbol{\mu}, T) = -\frac{1}{\beta}\sum_{k} \alpha_k^{(A)} \Lambda_k(\boldsymbol{\mu}, T), \qquad \Lambda_k = \ln\left(1 + \sum_{j=1}^M e^{\beta(\mu_j - f_j^k)}\right)$$

---

## 1. YK則と vdWP の結合に潜む代数的・幾何的規則性

YK 則（$-6N_{12}+2N_{14}+7N_{15}+12N_{16}=0$）と水分子数保存（$20N_{12}+24N_{14}+26N_{15}+28N_{16}=4N_w$）では、大ケージ $(14, 15, 16)$ の係数がともに等差数列（公差 $+5, +2$）であり、総ケージ数 $(1,1,1)$ も等差数列（公差 $0$）を成す。この共通零空間 $(0, +1, -2, +1)$ から以下の厳密恒等式が導かれる。

### (a) 総ケージ密度の $5^{12}$ 単独決定則
YK 則を満たす任意の FKCH 結晶 $A$ について：

$$29\,N_{\mathrm{cage}}^{(A)} - N_{12}^{(A)} = 5\,N_w^{(A)} \quad\Longleftrightarrow\quad \alpha_{\mathrm{tot}}^{(A)} = \frac{5 + \alpha_{12}^{(A)}}{29}$$

- 単一占有極限の最大ゲスト収容比（水和数 $1/\alpha_{\mathrm{tot}}$）は大ケージ内訳に無関係に $\alpha_{12}$ のみで決定される。
- $\mu \to \infty$（飽和極限）で $\mu$ に結合する傾きは $\alpha_{12}^{(A)}$ のみとなり、YK 三角形上で $\alpha_{12}$ を最大化する CS-II（$16/136$）が常に有利化する。

### (b) 大ケージ不均化恒等式と HS-I の Jensen 不安定化
3基底構造（CS-I, CS-II, HS-I）について、水分子数・総ケージ数・$5^{12}$ ケージ数が同時に完全相殺する唯一の線形結合が存在する：

$$23\,\boldsymbol{\alpha}^{(\mathrm{CS\text{-}I})} + 17\,\boldsymbol{\alpha}^{(\mathrm{CS\text{-}II})} - 40\,\boldsymbol{\alpha}^{(\mathrm{HS\text{-}I})} = (0,\; +1,\; -2,\; +1)$$

対応する vdWP 安定性差（HS-I vs. $\frac{23}{40}\text{CS-I} + \frac{17}{40}\text{CS-II}$ タイライン）は：

$$\eta \equiv \Delta\mu_c^{(\mathrm{HS\text{-}I})} - \left(\frac{23}{40}\Delta\mu_c^{(\mathrm{CS\text{-}I})} + \frac{17}{40}\Delta\mu_c^{(\mathrm{CS\text{-}II})}\right) = \frac{1}{40\beta}\left(\Lambda_{14} - 2\Lambda_{15} + \Lambda_{16}\right)$$

1. **$5^{12}$ ケージの完全消去**：$\Lambda_{12}$ が厳密に消えるため、$5^{12}$ 専用ヘルプガスは HS-I の相対安定性に一切寄与しない。
2. **Jensen 不等式による本質的不安定化**：$\Lambda(f) = \ln(1 + e^{\beta(\mu-f)})$ は $f$ の狭義凸関数であるため、$f^{15} \ge \frac{1}{2}(f^{14}+f^{16})$ であれば常に $\eta > 0$（HS-I 不利）となる。
3. **高フガシティ極限での $\mu$ 相殺**：$\mu \to \infty$ で $\eta \to \frac{1}{40}(2f^{15}-f^{14}-f^{16})$ の有限値に収束する。

### (c) FKCH 構造選択性の 2 パラメータ・ゲージ対称性
すべての FKCH 間自由エネルギー差 $\Delta\mu_c^{(A)} - \Delta\mu_c^{(B)}$ は、以下の変換群の下で厳密に不変である：

$$\Xi_k \longmapsto \Xi_k \cdot \lambda_1^{y_k} \cdot \lambda_2^{v_k}, \qquad y_k = (-6, 2, 7, 12),\quad v_k = (20, 24, 26, 28)$$

---

## 2. Langmuir 核の全正値性（Total Positivity）と構造転移回数の上限

任意の 2 構造 $A, B$ に対し、

$$\frac{\partial (\mu_w^{(A)} - \mu_w^{(B)})}{\partial \mu} = -f \sum_{k=1}^K \Delta\alpha_k \frac{1}{f + C_k^{-1}}$$

に現れる Cauchy 核 $K(f, x) = (f+x)^{-1}$ は $(0,\infty)^2$ 上で狭義全正値（$STP_\infty$）である。Schoenberg の符号変化減少定理より：

- ケージを親和性順 $f^{(1)} < \dots < f^{(K)}$ に並べた列 $(\Delta\alpha_{(1)}, \dots, \Delta\alpha_{(K)})$ の符号変化回数を $S^-$ とすると、全フガシティ領域 $(0,\infty)$ での $A \leftrightarrow B$ 相転移回数は**高々 $S^- + 1$ 回**。
- CS-I vs. CS-II（符号 $(-, +, -)$）では、$f^{14}$ が最小または最大のとき $S^- = 1$（単峰性、転移は高々2回）。3回以上のスイッチは $f^{14}$ が $f^{12}$ と $f^{16}$ の厳密に中間にある場合に限られる。

---

## 3. 多重占有の「仮想サブケージ分解」（Lee–Yang 零点）

ケージ大分配関数 $\Xi_k(f) = \sum_{n=0}^{n_{\max}} C_{k,n} f^n$ の根がすべて負の実根 $-1/a_{k,r}$ であるとき（$n_{\max}=2$ では $C_{k,1}^2 \ge 4 C_{k,2} \iff f_{(2)}^k - 2f_{(1)}^k \ge k_B T \ln 4$、すなわちケージ内斥力的相互作用）：

$$\ln \Xi_k(f) = \sum_{r=1}^{n_{\max}} \ln(1 + a_{k,r} f)$$

と因数分解され、多重占有系は有効 Langmuir 定数 $a_{k,r} > 0$ をもつ仮想単一占有サブケージ系と代数的に完全同型になる（全正値性も保存）。複素共役 Lee–Yang 零点が現れる強いケージ内引力領域でのみ、単一占有の転移回数上限を破る協同スイッチングが可能になる。

---

## 4. 多成分混合ハイドレートの厳密包除分解

任意の $M$ 成分混合ゲスト $(f_1, \dots, f_M)$ に対し：

$$\Delta\mu_c^{(A)}(f_1, \dots, f_M) = \sum_{j=1}^M \Delta\mu_c^{(A)}(f_j) - \frac{1}{\beta}\sum_k \alpha_k^{(A)} \ln Q_k^{\le 1}(\boldsymbol{f})$$

ここで $Q_k^{\le 1}(\boldsymbol{f}) \in (0, 1]$ は、各成分が純粋占有率 $\theta_{jk}^{\mathrm{pure}}$ で独立にケージ $k$ に入るとしたとき「高々 1 分子しか入らない確率」。特に 2 成分系（$M=2$）では：

$$\Delta\mu_c^{(A)}(f_1, f_2) = \Delta\mu_c^{(A)}(f_1, 0) + \Delta\mu_c^{(A)}(0, f_2) - \frac{1}{\beta}\sum_k \alpha_k^{(A)} \ln\!\left(1 - \theta_{1k}^{\mathrm{pure}}\theta_{2k}^{\mathrm{pure}}\right)$$

- 安定化量 $|\Delta\mu_c|$ は常に劣加法的（競合ペナルティ $\ge 0$）であり、等号成立は完全ケージ直交性（$\theta_{1k}^{\mathrm{pure}}\theta_{2k}^{\mathrm{pure}}=0$）のときのみ。
- MT2011 の $(X, Y)$ 平面上では、直交ヘルプガス系は純成分ベクトルの単純和となり、競合系のみが重複項分だけ曲がる。

---

## 5. トロピカル幾何・情報幾何的構造

- **トロピカル化**：$-\beta^{-1}\Lambda_k(\boldsymbol{\mu})$ は $-\max(0, \mu_1 - f_1^k, \dots, \mu_M - f_M^k)$ の Maslov 脱量子化（Log-Sum-Exp 平滑化）であり、$M$ 次元化学ポテンシャル相図はトロピカル超平面配置の有限温度平滑化として記述される。
- **Bregman / KL ダイバージェンス恒等式**：任意の 2 状態 $\boldsymbol{\mu}, \boldsymbol{\mu}'$ に対し、
  $$\beta\left[\Delta\mu_c^{(A)}(\boldsymbol{\mu}') - \Delta\mu_c^{(A)}(\boldsymbol{\mu}) + \mathbf{n}^{(A)}(\boldsymbol{\mu})\cdot(\boldsymbol{\mu}' - \boldsymbol{\mu})\right] = -\sum_k \alpha_k^{(A)} D_{\mathrm{KL}}\!\left(P_k(\boldsymbol{\mu}) \,\|\, P_k(\boldsymbol{\mu}')\right) \le 0$$

---

## 6. 今後の検討課題（物性・理論との結び付き）

- [ ] **HS-I 不安定化恒等式（§1b）の定量的検証**：実在分子や LJ ゲストの $f_{14}, f_{15}, f_{16}$ に対し、$\eta$ の曲率項と空格子化学ポテンシャル差のどちらが支配的か、また TS-I などの非 HS-I 構造（15面体含有構造）へどう一般化されるかを調べる。
- [ ] **全正値性による転移回数上限（§2）と実在高圧転移・Phase Change Agent の関係**：実在分子の $(f_{12}, f_{14}, f_{15}, f_{16})$ 序列と、多段転移（`sII -> TS-I -> sI` 等）の出現条件との対応を整理する。
- [ ] **多重占有の仮想サブケージ分解（§3）の適用限界**：$\mathrm{H}_2$, $\mathrm{N}_2$, $\mathrm{Ar}$, $\mathrm{CH}_4$ 等の実測／計算多重占有定数 $(C_{k,1}, C_{k,2})$ が $C_{k,1}^2 \ge 4 C_{k,2}$ を満たすか（実根か複素根か）を確認する。
- [ ] **混合包除分解（§4）とヘルプガス効果・閉鎖系相図**：$(X, Y)$ 平面での混合軌跡の曲がり具合を $\theta_{1k}^{\mathrm{pure}}\theta_{2k}^{\mathrm{pure}}$ から予測・分類できるか検討する。
- [ ] **非共面チャネル（Channel 1–3）との相互作用**：これらの厳密規則が、第4仮定の破れ（Wyckoff 分裂等）やケージ間相互作用（Channel 2）を入れたときにどう破れ・変形するかを整理する。

---

## 7. YK 則の幾何学的基礎と「格子歪みエネルギー」の定式化（`M2026F-vop` の中核テーマ）

> **プロジェクト移行メモ（2026-12-08）**: 旧 `vdwp+vop` の検討は本リポジトリ `M2026F-vop` に統合・発展させ、今後の構造生成・解析・作図はすべて **`M2026F-vop` 内＋GenIce3** で完結させる（旧 `vdwp+vop` はアーカイブ／放棄扱い）。

### (a) 位相幾何の限界と計量幾何（ユークリッド平坦性）の役割
- 3次元トーラス $\mathbb{T}^3$ 上の FK 充填では、Euler の公式 $\chi(\mathbb{T}^3)=V-E+F-C=0$ は水分子数保存則の下で恒等的に成立するため、純粋な位相幾何だけでは YK 則を証明できない（Dutour Sikirić, Delgado-Friedrichs & Deza, *Acta Cryst. A* **66**, 602, 2010 により位相的な non-YK 反例が構成済み）。
- しかし、双対の正四面体充填が3次元ユークリッド空間 $\mathbb{E}^3$ を歪みなく平坦に埋めるための Coxeter 理想平均面角数 $q_0 = 2\pi / \arccos(1/3) \approx 5.10430$ から導かれる**曲率ゼロ超平面**は、
  $$-6\,N_{12} + 2.588\,N_{14} + 6.882\,N_{15} + 11.176\,N_{16} = 0$$
  となり、厳密な YK 平面（$-6N_{12} + 2N_{14} + 7N_{15} + 12N_{16} = 0$）に極めて近接している。
- 一方、厳密な整数比 $(-6, 2, 7, 12)$ の起源は、基本構成単位（CS-I / CS-II / HS-I 型ユニット）の整合な貼り合わせ、すなわち $-72^\circ$ 転傾線ネットワーク（major skeleton）の局所配置則にある。

### (b) 格子歪みの定式化に向けた検討課題
Sikirić らの non-YK 反例はいずれも歪みが過大で物理的に不安定である。この事実を定量化することで、空ハイドレート格子の歪みエネルギー推定問題（旧 VOP モデルの限界突破）に直結する：
- [x] **大域曲率歪み＋局所・中距離転傾線歪みの分解と実証（§8 参照）**：空ハイドレートの格子歪みエネルギー $E_{\mathrm{strain}}$ を、平均曲率残差 $\bar{q} - q_0$、局所曲率分散 $S_{\mathrm{loc}}$、勾配エネルギー $S_{\mathrm{grad}}$、およびグラフ Green 関数 $S_{\mathrm{el}}(\xi)$ に分解して定式化し、75 FK 構造＋準結晶近似結晶列で 30 変数 VOP を凌駕することを実証済み。
- [ ] **離散 Gauss–Bonnet / Regge 計算による下界評価**：四面体二面角の過不足（五角形 $+7.36^\circ$、六角形 $-63.17^\circ$、欠陥四・七角形 $+77.88^\circ / -133.70^\circ$）から、VOP / VFF エネルギーの下界および連続体弾性係数との厳密対応を導出する。
- [ ] **major skeleton トポロジーと YK 整数比の対応**：転傾線グラフのどの局所禁止則が厳密に $-6N_{12}+2N_{14}+7N_{15}+12N_{16}=0$（特に大ケージ係数の等差数列 $2, 7, 12$）を導くかを明確化する。

---

## 8. 離散 Regge 曲率・グラフ Green 関数モデル（Regge-Green 理論）の実証と今後の展開

### (a) 定式化：水素結合グラフ上の Regge 曲率場とスペクトル・モーメント
各 $q$ 員環（双対四面体充填の辺）が担う Regge 欠損角を $\delta_q = (q_0 - q)\arccos(1/3)$ とし、水分子 $i$ を通る 6 個の環の平均曲率 $\kappa_i = \frac{1}{6}\sum_{\alpha=1}^6 \delta_{q_{i,\alpha}}$ および中心化曲率場 $\boldsymbol{\kappa}_c = \boldsymbol{\kappa} - \bar{\kappa}\mathbf{1}$ を定義する。4 配位水素結合グラフのラプラシアン $L = 4I - A$ に対し、曲率場のスペクトル・モーメント（純粋に位相的・座標不要・ゲージ自由度ゼロ）として以下を定義する：

- **大域曲率残差**：$q_{\mathrm{diff}} = \bar{q} - q_0$、$S_{\mathrm{glob}} = (\bar{q} - q_0)^2$
- **局所曲率分散（0次）**：$S_{\mathrm{loc}} = \frac{1}{N_w}\boldsymbol{\kappa}_c^\top \boldsymbol{\kappa}_c$
- **Dirichlet 勾配エネルギー（1次）**：$S_{\mathrm{grad}} = \frac{1}{N_w}\boldsymbol{\kappa}_c^\top L \boldsymbol{\kappa}_c$
- **遮蔽付き／無遮蔽グラフ Green 関数弾性エネルギー（$-1$次）**：
  $$S_{\mathrm{el}}(\xi) = \frac{1}{N_w}\boldsymbol{\kappa}_c^\top \left(L + \xi^{-2} I\right)^{-1} \boldsymbol{\kappa}_c, \qquad S_{\mathrm{el}}(\infty) = \frac{1}{N_w}\boldsymbol{\kappa}_c^\top L^+ \boldsymbol{\kappa}_c$$

### (b) 75 FK 構造＋準結晶近似結晶列での実証結果（2026-12-08）
解析スクリプト：[scripts/benchmark_regge_strain.py](scripts/benchmark_regge_strain.py), [scripts/plot_regge_benchmark.py](scripts/plot_regge_benchmark.py)／データ：[data/regge_strain_catalog.csv](data/regge_strain_catalog.csv), [data/regge_strain_benchmark.json](data/regge_strain_benchmark.json)／図：[figures/regge_strain_benchmark.png](figures/regge_strain_benchmark.png)。

| モデル | 変数数 | mW LOO-CV | mW Cockayne MAE | mW Stampfli MAE | TIP4P/Ice LOO-CV | TIP4P Cockayne MAE | TIP4P Stampfli MAE |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **30-VOP ベースライン** | 30 | `138.0 J/mol` | `28.4 J/mol` | `76.9 J/mol` | `157.2 J/mol` | `21.9 J/mol` | `81.8 J/mol` |
| **Regge-Green 4p** ($S_{\mathrm{el}}(\infty), S_{\mathrm{el}}(2), S_{\mathrm{loc}}, S_{\mathrm{grad}}$) | 4 | `112.1 J/mol` | `42.1 J/mol` | `16.7 J/mol` | `114.1 J/mol` | `19.9 J/mol` | `11.4 J/mol` |
| **Regge-Green 5p** (`+ q_diff`) | **5** | **`103.1 J/mol`** | **`6.1 J/mol`** | **`3.9 J/mol`** | **`112.0 J/mol`** | **`3.1 J/mol`** | **`4.6 J/mol`** |
| **Regge-Green 6p** (`+ s_glob`) | **6** | `104.4 J/mol` | **`5.9 J/mol`** | `5.0 J/mol` | `113.3 J/mol` | **`1.8 J/mol`** | **`1.8 J/mol`** |

得られた 3 つの主要な物理的知見：
1. **長距離・無遮蔽弾性場（$\nabla^{-2}$）の支配**：$S_{\mathrm{el}}(\xi)$ と $E^0$ の単独相関係数は $\xi = 0 \to 0.5 \to 1 \to 2 \to 4 \to 8 \to \infty$ で $r = 0.24 \to 0.77$（mW）／$0.79$（TIP4P/Ice）へと単調増加し、無遮蔽極限 $L^+$ で最大となる（従来の立体角指標 $r=0.56$ を大幅に上回る）。
2. **Laves ポリタイプ列のパラメータゼロ線形解像**：1 次殻の $S_{\mathrm{loc}}, S_{\mathrm{grad}}$ が完全同一の 5 構造（`CS2 → FK6layers → C36 → FK9layers → C14`）に対し、$S_{\mathrm{el}}(\infty)$ は $0.002879 \to 0.003179$ と等間隔に増加し、実エネルギー差（$0 \to +35.7\text{ J/mol}$）と傾き $\approx 120\text{–}126\text{ kJ/mol}$ で 1% 精度の直線関係を示す。
3. **`TS-I`・12 回対称 `Stampfli` の凸包下安定化（曲率遮蔽機構）**：`TS-I` の $S_{\mathrm{el}}(\infty) = 0.00727$ は `CS-I–HS-I` 弦（$0.00769$）より $-0.00042$ 低く、`HS-I` の高密度転傾線を `CS-I` ユニットで希釈・遮蔽する長距離弾性効果として $-39\text{–}49\text{ J/mol}$ の安定化を定量説明する。同組成の `Hcomp`（$0.00752$）との $+21\text{ J/mol}$ 差も再現する。

### (c) 今後の展開ロードマップ（`M2026F-vop` + GenIce3）
- [ ] **1. GenIce3 基盤への完全移行と再現パイプライン整備**
  - 今後の全構造生成（FK カタログ、10回・12回対称準結晶近似結晶、欠陥・非 YK 構造）を **GenIce3** に統一し、すべてのデータ・解析・作図を `M2026F-vop` 内で完結させる。
- [x] **2. 非 YK 構造・非 FK クラスレートおよび 4/7 員環トポロジカル欠陥（キンク）への外挿検証（2026-12-08 完了）**
  - スクリプト：[scripts/01_test_nonyk_and_kinks.py](scripts/01_test_nonyk_and_kinks.py), [scripts/02_plot_nonyk_kinks.py](scripts/02_plot_nonyk_kinks.py)／データ：[data/nonyk_kink_results.json](data/nonyk_kink_results.json)／図：[figures/nonyk_kink_extrapolation.png](figures/nonyk_kink_extrapolation.png)。
  - 各水分子の 6 個の O–O–O 角ごとの最短環サイズ $q_{i,\alpha} = \mathrm{dist}_{G\setminus\{i\}}(n_a, n_b)+2$ により、任意の 4 配位ネットワークへ Regge 曲率場を一般化し、GenIce3 で生成した非 FK クラスレート・クラスラシル・ゼオライト氷・氷多形・CRN および純粋 FK（`CS2, TS1, HS1`）中の 4/7 員環 WWW 結合スイッチ欠陥に対して **FK 訓練済みモデルのゼロ再フィット外挿** を実施。
  - **得られた 3 つの物理的帰結（理論の適用限界の明確化）**：
    1. **非 FK クラスラシルへのゼロ再フィット外挿成功**：$q_{\mathrm{diff}}$ を除いた純粋曲率 4 パラメータモデル `Regge_4p`（FK のみで訓練）は、4・5・6・8 員環を含む非 FK クラスラシル `NON`（実測 `-49.58` vs 予測 `-49.78 kJ/mol`）および `SGT`（実測 `-48.98` vs 予測 `-49.28 kJ/mol`）の $+1.7\text{–}2.3\text{ kJ/mol}$ の不安定化を再フィットなしで定量再現した（一方、YK 平面の狭い範囲でフィットした `q_diff` 線形項は非 YK 側で発散するため、汎用化には不適）。
    2. **4/6 員環の頂点内符号相殺と「2 機構歪みマップ」**：`HS3`（sH）や `SOD`（ソーダライト：$4^6 6^8$）では、同一水分子上の 4 員環（$\delta_4 = +77.9^\circ$）と 6 員環（$\delta_6 = -63.2^\circ$）が平均操作 $\kappa_i = \frac{1}{6}\sum_\alpha \delta_{q_{i,\alpha}}$ で互いに打ち消し合い、$S_{\mathrm{el}}(\infty)$ が見かけ上小さく（`SOD` では厳密に 0）なる。これに対し **頂点内環歪み $\langle \delta_q^2 \rangle$（符号相殺なし）** と **長距離弾性 $S_{\mathrm{el}}(\infty)$** の 2 軸をとると、純粋 FK（$\langle\delta_q^2\rangle \approx 0.14$ で一定、$S_{\mathrm{el}}(\infty)$ が支配）と非 FK 構造（$\langle\delta_q^2\rangle$ が急増）の物理機構が完全に分離される。
    3. **4/7 員環トポロジカル欠陥（キンク）の生成エネルギーと面外パッカリング限界**：純粋 FK 中の 4 配位 4/7 員環 WWW 欠陥は、`CS2`（`56.2`）・`TS1`（`56.3`）・`HS1`（`55.7 kJ/mol`）とホストに依らず **普遍的な約 `56 kJ/mol`（273 K で $\sim 25\,k_B T$）** を示し、純粋 FK の速度論的トラッピングを定量裏付けした。FK 訓練済み `Regge_4p` は `116–208 kJ/mol` と 2–3 倍の上界を与えるが、これは **7 員環（および氷 `Ih`/`Ic` の 6 員環）が面外へパッカリング（椅子型・舟型緩和）して歪みを逃がせる** ためであり、Regge-Green 理論は「環がほぼ平面に拘束される凸ケージ充填」に対する**剛体面弾性上界**として正確に位置づけられる。
- [ ] **3. スペクトル高次項（双調和項 $(L^+)^2$）と残存 `~100 J/mol` 誤差の物理的解明**
  - 3 次元転傾線弾性論に現れる双調和項 $\boldsymbol{\kappa}_c^\top (L^+)^2 \boldsymbol{\kappa}_c$ や、曲率場の異方性テンソル（空間方向別ラプラシアン）、3 次非線形項（$\kappa_c^3$ 結合）の寄与を検証し、残存誤差の起源（特に `Struct08` 等の極端な高歪み相）を特定する。
- [ ] **4. 有限温度振動 $f^{(h)}(T)$・モル体積 $v_w$・非平面 vdWP Channel 1（$\delta f_j^k$）の幾何予測**
  - 局所曲率分散 $S_{\mathrm{loc}}$ と TIP4P/Ice の秤動（libration）軟化 $\Delta f^{(h)}$ の相関、および各ケージ周囲の **Regge 曲率場の単極子（体積膨張 $\delta R_k$）・四重極子（非球形度）** から非平面 vdWP の Channel 1 摂動 $\delta f_j^k$ を直接予測できるか検証する。
- [ ] **5. 論文構成の刷新（VOP の上位理論としての Regge-Green 弾性論）**
  - 「局所線形 VOP（第 2 No-Go 定理の枠組み）」と対比する形で、「長距離・無遮蔽 Regge 曲率 Green 関数によるゲージフリー骨格歪み・エネルギー理論」を中核に据えた論文ストーリーと図表セットを `M2026F-vop` 内で整備する。


