# A Multi-Scale CNN-LSTM-Attention Framework with Leakage-Free Contiguous Calibration for Wearable Affect Recognition on WESAD

**Authors:** Dr. B. Padmaja, Jadhav Gajanand, Ajay Gopagoni, and Marepalli Sanjay  
**Affiliation:** Department of CSE (AI&ML), Institute of Aeronautical Engineering, Dundigal, Hyderabad, India

---

## Abstract

Monitoring mental stress continuously from wearable sensors is difficult largely because human bodies do not share a single physiological baseline. Differences in resting heart rate and skin conductance cause subject-independent models to struggle on unseen users and confuse positive high arousal (amusement) with baseline or stress. In this work, we extract four synchronized 32 Hz physiological channels strictly from chest ECG (700 Hz) and wrist EDA (4 Hz) in the WESAD dataset—bandpass ECG (`0.5–15 Hz`), instantaneous heart rate (`BPM`), low-pass EDA (`<1.5 Hz`), and DC-invariant phasic EDA (`0.05–1.5 Hz`)—and pair them with a Multi-Scale Residual 1D-CNN, two-layer LSTM, and temporal self-attention network. Crucially, we eliminate evaluation leakage by fitting `RobustScaler` strictly on training subjects, holding out a validation subject for early stopping (nested Leave-One-Subject-Out), and enforcing strictly chronological, non-overlapping splits during calibration. Under nested LOSO across 15 subjects (6,540 windows), isolating cardiac and electrodermal pathways (`dual_no_attn`) achieves **61.89% ± 18.04%** mean accuracy (0.5543 Macro-F1), whereas joint fusion (`joint_fusion`) achieves **55.16% ± 13.68%** generically due to uncalibrated baseline offsets. When personalized on the earliest 20% of each condition followed by a temporal guard gap (5,208 completely unseen evaluation windows) using smoothed class weights, light calibration augmentation, and cosine learning-rate decay, adapting all joint-fusion layers (`full_unfrozen_20pct`) improves mean accuracy from **55.53% ± 13.82%** to **80.47% ± 15.92%** (**80.59%** pooled raw, **81.51%** 5-window smoothed, Wilcoxon $p = 0.000122$), boosting Macro-F1 from **0.5300** to **0.7841** (**0.7912** smoothed), `Stress` F1 to **0.9417** (`AUC = 0.996`), and `Amusement` recall to **74.24%** (`AUC = 0.891`).

---

## 1. Introduction

Short-term stress helps us respond to immediate challenges, whereas chronic stress increases risks of cardiovascular disease, metabolic disorders, and anxiety [1]. Clinical questionnaires such as the Perceived Stress Scale capture only isolated snapshots and rely on memory [2]. Wearable devices that record cardiac and electrodermal activity offer continuous, objective tracking outside clinics [3], [4].

Two challenges limit practical affect detection: resting physiological baselines differ sharply across individuals, and high-arousal emotions like amusement and stress trigger overlapping sympathetic responses [5]. Furthermore, benchmark scores can look artificially high when subject-wide normalization or randomly shuffled overlapping windows leak future test information into training.

In this study, staying strictly on **ECG and EDA**, we derive heart-rate (`BPM`) and DC-invariant phasic-EDA channels alongside filtered waveforms, ablate modality routing under nested LOSO, and evaluate chronological, non-overlapping class-weighted calibration across freezing regimes and budgets.

---

## 2. Related Work

Early wearable affect systems extracted handcrafted heart-rate variability (HRV) metrics and convex-decomposed skin conductance features (`cvxEDA`) [6]–[8]. On WESAD, Schmidt et al. [9] achieved up to **80.34%** 3-class accuracy (chest AdaBoost) and **93.12%** binary accuracy (chest LDA) under LOSO validation. Deep learning models replaced manual feature engineering with waveform encoders [10]–[12]: Bobade and Vani [13] achieved **84.32%** (3-class) and **95.21%** (binary) using multimodal features and neural networks, while Hssayeni and Ghoraani [14] reached **79%** 3-class accuracy via multimodal 1D-CNN fusion. Self-attention [15] highlights salient autonomic bursts, and transfer learning [16] adapts population models to individual baselines.

---

## 3. Dataset and Leakage-Free Methodology

### 3.1 WESAD Signals & Four Derived ECG+EDA Channels
We use all **15 available WESAD subjects** (`S2`–`S17`; 12 male, 3 female) covering `Baseline`, `Stress` (Trier Social Stress Test), and `Amusement` [9]. Strictly from chest **ECG** (700 Hz) and wrist **EDA** (4 Hz), we build 4 synchronized 32 Hz channels: bandpass ECG (`0.5–15 Hz`, `8/175` polyphase resampling), instantaneous Heart Rate (`BPM` from QRS peak intervals, clipped `[40, 180]`), low-pass EDA (`<1.5 Hz`, `8/1` polyphase upsampling), and phasic EDA (`0.05–1.5 Hz`). Only 100% pure single-class 10-second windows (`320` samples, `160`-sample step) are kept, yielding **6,540 windows** (`3,492` Baseline, `1,964` Stress, `1,084` Amusement) (Fig. 1).

![Fig. 1: Real synchronized WESAD 10-second ECG and EDA windows from subject S2](results/Figure_1_WESAD_Signals.png)

Inside every fold, `RobustScaler` is fit **only on the 13 training subjects** and applied unchanged to validation and test subjects. Training windows are augmented (`4x`) with jitter, scaling, and cubic-spline magnitude warping.

### 3.2 Multi-Scale CNN-LSTM-Attention Model
Our joint model (`joint_fusion`, Fig. 2) processes `[B, 320, 4]` windows via:
1. **Multi-Scale Residual 1D-CNN:** Two multi-scale residual blocks (`k = {3, 7, 15}`, `4 -> 32 -> 64`) with `BatchNorm1d` [17], `ReLU`, `MaxPool1d(2)`, and concatenated global average + max pooling (`64`-dim).
2. **2-Layer LSTM + Self-Attention:** Two stacked LSTM layers (`input_size=4`, `hidden_size=64`, dropout `0.25` [18]) followed by scalar additive self-attention [15] (`64`-dim).
3. **Fusion Classifier:** Concatenation (`128`-dim) -> `Linear(128->64) + LayerNorm + ReLU + Dropout(0.4) + Linear(64->3)` trained with class-weighted cross-entropy and `AdamW` [19] (`lr=1e-3`, `weight_decay=1e-3`).

![Fig. 2: Multi-Scale CNN-LSTM-Attention architecture](results/Figure_2_Architecture.png)

### 3.3 Nested LOSO and Contiguous Non-Overlapping Calibration
For each test subject $s_i$, $s_{(i+1)\bmod 15}$ acts as an independent validation fold for LR scheduling and early stopping. During personalization, calibration uses the earliest $5\%, 10\%,$ or $20\%$ of chronological windows inside each condition, and evaluation uses only windows starting at or after the `20%` boundary end timestamp (`5,208` unseen windows, zero overlap). Fine-tuning uses smoothed class weights ($\sqrt{w_c}$), `3x` light calibration augmentation, and `AdamW` (`lr=5e-4`, `weight_decay=5e-3`) with cosine annealing over 20 epochs.

---

## 4. Results

### 4.1 Nested-LOSO Architecture Ablations
Training and validation curves across all 15 folds are shown in Fig. 3. Under uncalibrated generic LOSO (Table 1), isolating cardiac and electrodermal streams (`dual_no_attn`: **61.89%**, `dual_stream`: **61.52%**) outperforms single-modality models (`55.81%`, `57.44%`) and joint fusion (`55.16%`).

![Fig. 3: Mean +/- SD training and validation curves across 15 Nested-LOSO folds](results/Figure_3_Training_Curves.png)

| Model Variant | Mean Fold Acc (%) | Pooled Acc (%) | Macro-F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: |
| ECG + HR Only (Multi-Scale CNN) | 55.81 ± 22.15 | 55.87 | 0.5175 | 0.5763 |
| EDA + Phasic Only (LSTM + Attn) | 57.44 ± 17.08 | 57.35 | 0.4842 | 0.5674 |
| Joint Hybrid (`joint_fusion`) | 55.16 ± 13.68 | 55.23 | 0.5266 | 0.5701 |
| Dual-Stream Isolated (`dual_stream`) | 61.52 ± 18.08 | 61.65 | 0.5320 | 0.6106 |
| **Dual-Stream Isolated (No Attn)** | **61.89 ± 18.04** | **61.94** | **0.5543** | **0.6265** |

### 4.2 Contiguous Personalization & Freezing Analysis
On the `5,208` strictly non-overlapping evaluation windows, `full_unfrozen_20pct` improves mean fold accuracy from **55.53% ± 13.82%** to **80.47% ± 15.92%** (**80.59%** pooled raw, **81.51%** 5-window smoothed, Wilcoxon $p = 0.000122$), outperforming both `frozen_cnn_20pct` (**74.91%**, $p = 0.00061$) and `head_only_20pct` (**72.46%**, $p = 0.00116$). `Stress` reaches **0.9417 F1** (`99.36%` precision, `AUC = 0.996`), `Baseline` reaches **0.8143 F1**, and `Amusement` recall rises to **74.24%** (**0.5962 F1**, `AUC = 0.891`) (Figs. 4–7).

![Fig. 4: Confusion matrices for Generic Nested-LOSO and Personalized Full-Unfrozen 20%](results/Figure_4_Confusion_Matrices.png)

![Fig. 5: Architecture ablation and contiguous calibration budget/freezing ablation](results/Figure_5_Ablation_Comparison.png)

![Fig. 6: Per-subject Generic vs. Personalized accuracy across 15 WESAD subjects](results/Figure_6_Subject_Personalization.png)

![Fig. 7: One-vs-Rest ROC curves and empirical calibration reliability diagram](results/Figure_7_ROC_and_Calibration.png)

---

## 5. Discussion and Conclusion

Removing scaling, early-stopping, and overlapping-window leakage shows that generic 3-class generalization on WESAD (`61.89%`) is much harder than leaky benchmarks suggest. Adding derived `HR (BPM)` and `Phasic EDA` channels strictly from `ECG + EDA`, combined with class-weighted cosine-LR calibration on a non-overlapping 20% chronological prefix, lifts accuracy to **80.59% raw / 81.51% smoothed** (**0.7841 / 0.7912** Macro-F1, $p = 0.000122$), confirming that lightweight personalization resolves inter-subject autonomic ambiguity.

---

## References

[1] A. Díaz-García et al., *BMC Psychiatry*, vol. 20, no. 1, p. 56, Dec. 2020.  
[2] P. J. Bota et al., *IEEE Access*, vol. 7, pp. 140990–141020, 2019.  
[3] L. Shu et al., *Sensors*, vol. 18, no. 7, p. 2074, Jun. 2018.  
[4] A. Dzedzickis et al., *Sensors*, vol. 20, no. 3, p. 592, Jan. 2020.  
[5] S. D. Kreibig, *Biol. Psychol.*, vol. 84, no. 3, pp. 394–421, Jul. 2010.  
[6] J. Wijsman et al., in *Proc. IEEE EMBC*, Aug. 2011, pp. 1798–1801.  
[7] A. Greco et al., *IEEE Trans. Biomed. Eng.*, vol. 63, no. 4, pp. 797–804, Apr. 2016.  
[8] J. A. Healey and R. W. Picard, *IEEE Trans. Intell. Transp. Syst.*, vol. 6, no. 2, pp. 156–166, Jun. 2005.  
[9] P. Schmidt et al., in *Proc. 20th ACM ICMI*, Oct. 2018, pp. 400–408.  
[10] S. Oh et al., *Sensors*, vol. 20, no. 3, p. 866, Feb. 2020.  
[11] Y. LeCun et al., *Nature*, vol. 521, no. 7553, pp. 436–444, May 2015.  
[12] S. Hochreiter and J. Schmidhuber, *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, Nov. 1997.  
[13] P. Bobade and M. Vani, in *Proc. 2nd Int. Conf. ICIRCA*, Jul. 2020, pp. 51–57.  
[14] M. D. Hssayeni and B. Ghoraani, *IEEE Access*, vol. 9, pp. 21642–21652, Feb. 2021.  
[15] A. Vaswani et al., in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 5998–6008.  
[16] S. J. Pan and Q. Yang, *IEEE Trans. Knowl. Data Eng.*, vol. 22, no. 10, pp. 1345–1359, Oct. 2010.  
[17] S. Ioffe and C. Szegedy, in *Proc. ICML*, 2015, pp. 448–456.  
[18] N. Srivastava et al., *J. Mach. Learn. Res.*, vol. 15, no. 1, pp. 1929–1958, 2014.  
[19] I. Loshchilov and F. Hutter, in *Proc. ICLR*, 2019.
