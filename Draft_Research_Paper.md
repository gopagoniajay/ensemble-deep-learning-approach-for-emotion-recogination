# A Multi-Scale CNN-LSTM-Attention Framework with Leakage-Free Contiguous Calibration for Wearable Affect Recognition on WESAD

**Authors:** Dr. B. Padmaja, Jadhav Gajanand, Ajay Gopagoni, and Marepalli Sanjay  
**Affiliation:** Department of CSE (AI&ML), Institute of Aeronautical Engineering, Dundigal, Hyderabad, India  
**Contact:** b.padmaja@iare.ac.in, 23951a6649@iare.ac.in, 24955a6601@iare.ac.in, 23951a66h1@iare.ac.in

---

## Abstract

Inter-subject physiological variability remains a fundamental bottleneck in wearable affect recognition: models trained on one population frequently misclassify unseen users due to differences in resting heart rate, electrodermal baseline, and autonomic reactivity. In this study, we investigate both physiological feature representation and leakage-free subject-specific calibration on the 3-class WESAD benchmark (`Baseline`, `Stress`, `Amusement`) using synchronized chest electrocardiogram (ECG, 700 Hz) and wrist electrodermal activity (EDA, 4 Hz) signals resampled to 32 Hz via rational polyphase filtering. Strictly from these two sensors, we derive a four-channel representation comprising bandpass ECG (`0.5–15 Hz`), instantaneous heart rate (`BPM` via QRS R-peak detection), low-pass wrist EDA (`<1.5 Hz`), and DC-invariant phasic EDA (`0.05–1.5 Hz`), paired with a Multi-Scale Residual 1D-CNN, two-layer LSTM, and temporal self-attention network. Under a strictly leakage-free nested Leave-One-Subject-Out (LOSO) protocol (13 training, 1 validation, 1 held-out test subject, with training-only `RobustScaler` normalization across 6,540 windows), isolating cardiac and electrodermal pathways (`dual_no_attn` / `dual_stream`) achieves **61.89% ± 18.04%** / **61.52% ± 18.08%** mean fold accuracy (up to 0.5543 Macro-F1), whereas joint fusion (`joint_fusion`) achieves **55.16% ± 13.68%** generically due to uncalibrated baseline offsets. We then evaluate rapid personalization using strictly chronological, non-overlapping calibration blocks (the earliest 20% of each condition followed by a temporal guard gap, leaving 5,208 completely unseen evaluation windows) with smoothed class weights, light calibration augmentation, and cosine learning-rate decay. Adapting all joint-fusion layers (`full_unfrozen_20pct`) improves mean accuracy from **55.53% ± 13.82%** (0% generic baseline on the same evaluation windows) to **80.47% ± 15.92%** (**80.59%** pooled raw; **81.51%** with 5-window temporal smoothing; Wilcoxon $p = 0.000122$), raising pooled Macro-F1 from **0.5300** to **0.7841** (**0.7912** smoothed), `Stress` F1 from **0.7496** (generic LOSO) to **0.9417** (`AUC = 0.996`), and `Amusement` F1 to **0.5962** (`74.24%` recall, `AUC = 0.891`). Our findings demonstrate that removing window-overlap and scaling leakage exposes real inter-subject limits while showing that full-network class-weighted calibration over physiological heart-rate and phasic-EDA channels significantly resolves multi-class affect ambiguity.

**Index Terms**—Affective Computing, Convolutional Neural Networks, Electrocardiogram, Electrodermal Activity, Long Short-Term Memory, Personalization, Self-Attention, Stress Detection, WESAD.

---

## I. Introduction

Chronic psychological stress contributes substantially to cardiovascular disease, metabolic dysfunction, immune suppression, and mood disorders [1]. Traditional clinical assessment relies on episodic self-report instruments such as the Perceived Stress Scale and the State-Trait Anxiety Inventory, which suffer from recall bias and cannot support continuous ambulatory monitoring [2]. Wearable physiological sensing—combining cardiac activity and electrodermal activity (EDA)—offers an objective, continuous alternative outside clinical settings [3], [4].

Translating raw physiological time series into discrete affective states remains challenging for two primary reasons. First, individuals exhibit large baseline differences in resting heart rate, heart-rate variability (HRV), and tonic skin conductance level—the **inter-subject personalization gap**. Second, opposing high-arousal emotions such as psychological **stress** and **amusement** both activate the sympathetic nervous system, elevating heart rate and phasic skin conductance responses [5]. Without user-specific baseline anchoring, subject-independent classifiers routinely confuse amusement with baseline or stress.

Equally critical, many deep learning studies on wearable affect datasets unintentionally inflate reported performance through subtle evaluation leakage: fitting subject-wide scalers across future stress/amusement recordings, performing early stopping on the held-out test subject, or randomly shuffling overlapping sliding windows across training and test sets. When overlapping windows are randomly split, adjacent windows share raw samples across partitions, turning temporal generalization into near-duplicate memorization.

To address both modeling accuracy and methodological rigor strictly using **ECG and EDA**, this work makes three contributions:
1. **Strict Leakage-Free Benchmark & Derived Physiological Channels:** We synchronize WESAD chest ECG and wrist EDA via exact rational polyphase resampling (`8/175` and `8/1` to 32 Hz), extract two additional physiological channels strictly from the same sensors (instantaneous Heart Rate in BPM and DC-invariant Phasic EDA), enforce pure single-class windows, fit `RobustScaler` strictly on training subjects per fold, use a held-out validation subject for early stopping (nested LOSO), and enforce chronologically non-overlapping calibration/evaluation splits with a temporal guard gap.
2. **Multi-Scale CNN-LSTM-Attention Architecture & Ablation:** We design a hybrid network pairing a multi-scale residual 1D-CNN (`k = {3, 7, 15}`) and a 2-layer LSTM + temporal self-attention pathway, comparing modality-isolated (`ecg_only`, `eda_only`, `dual_stream`, `dual_no_attn`) vs. joint (`joint_fusion`) fusion under nested LOSO.
3. **Class-Weighted Contiguous Calibration & Freezing Analysis:** On 5,208 strictly non-overlapping evaluation windows across 15 subjects, we benchmark layer-freezing strategies (`head_only`, `frozen_cnn`, `full_unfrozen`) and calibration budgets (`5%`, `10%`, `20%`), showing that full-network class-weighted cosine-LR calibration achieves **80.47% ± 15.92%** (**80.59%** pooled raw, **81.51%** smoothed, $p = 0.000122$).

---

## II. Related Work

### A. Feature-Engineered Approaches
Early wearable stress detection relied on domain-specific summary statistics, including time- and frequency-domain HRV indices (e.g., SDNN, RMSSD, LF/HF) and convex optimization decomposition of EDA into tonic and phasic components (`cvxEDA`) [6], [7]. Healey and Picard [8] demonstrated physiological stress tracking during naturalistic driving. Introducing the WESAD dataset, Schmidt et al. [9] evaluated handcrafted multimodal features using classical classifiers under LOSO cross-validation, achieving up to **80.34%** accuracy for 3-class classification (`Baseline`, `Stress`, `Amusement`) with chest AdaBoost and **93.12%** for binary (`Stress` vs. `Non-Stress`) classification with LDA. However, manual summary features discard fine-grained intra-window waveform structure [10].

### B. Deep Learning and Multimodal Fusion
End-to-end deep learning eliminates manual feature engineering by learning representations directly from physiological waveforms [11]. One-dimensional CNNs capture local morphological structures such as QRS complexes [10], whereas recurrent architectures such as LSTMs model longer-horizon temporal dynamics [12]. On WESAD, Bobade and Vani [13] reported **84.32%** (3-class) and **95.21%** (binary) accuracy using multimodal physiological features with feed-forward deep neural networks, and Hssayeni and Ghoraani [14] reported **79%** 3-class accuracy (0.78 F1) using deep CNN multimodal fusion. Self-attention mechanisms [15] further allow sequence models to weight salient physiological events dynamically.

### C. The Generalization Bottleneck and Transfer Personalization
Subject-independent LOSO accuracy on 3-class WESAD typically plateaus near 55–80% depending on sensor scope and scaling strictness, whereas higher accuracies (>90%) are commonly achieved either by collapsing the task into binary stress detection [9], [13] or by subject-dependent validation. Transfer learning [16] offers a practical middle ground: pre-training on a population corpus and fine-tuning on a small labeled calibration segment from the target user. However, evaluating personalization fairly requires strict chronological separation without overlapping windows between calibration and evaluation.

---

## III. Materials and Methods

### A. Dataset and Scope
We evaluate on the publicly available **WESAD** (Wearable Stress and Affect Detection) dataset [9], comprising synchronized physiological recordings from **15 healthy adults** (`S2`–`S17`; 12 male, 3 female; subjects `S1` and `S12` were discarded in the original release due to sensor malfunction). Each participant completed three labeled affective conditions:
1. **Baseline (Class 0):** ~20 minutes of neutral reading.
2. **Stress (Class 1):** ~10 minutes under the Trier Social Stress Test (impromptu public speaking and mental arithmetic).
3. **Amusement (Class 2):** ~6.5 minutes watching humorous video clips.

Staying strictly within two autonomic modalities, we extract chest **ECG** (RespiBAN, 700 Hz) and wrist **EDA** (Empatica E4, 4 Hz).

### B. Signal Preprocessing, Derived Channels, and Windowing
To prevent aliasing and inter-modality misalignment, signals are processed into four synchronized 32 Hz channels:
1. **Bandpass ECG (`0.5–15.0 Hz`):** 4th-order zero-phase Butterworth bandpass filter on 700 Hz ECG, resampled via exact rational polyphase filtering (`up=8, down=175`) to 32 Hz:
   $$x_r[m] = \sum_{n=-\infty}^{\infty} x[n] \cdot h(mL - nM)$$
2. **Instantaneous Heart Rate (`HR`, BPM):** Extracted strictly from 700 Hz ECG using a `5–15 Hz` QRS bandpass filter and adaptive R-peak detection (`distance = 0.32 s`, `prominence = 0.45 * P95`), converted to BPM (`60 / RR`, clipped to `[40, 180]`), linearly interpolated to 32 Hz, and smoothed at `0.5 Hz`.
3. **Low-Pass Wrist EDA (`<1.5 Hz`):** 4th-order Butterworth low-pass filter on 4 Hz EDA, polyphase-upsampled (`up=8, down=1`) to 32 Hz to retain tonic level and phasic responses.
4. **Phasic Wrist EDA (`0.05–1.5 Hz`):** 3rd-order Butterworth bandpass filter on 4 Hz EDA, polyphase-upsampled (`8/1`) to 32 Hz to isolate sweat-burst dynamics independent of subject DC skin-conductance offsets.

Synchronized 32 Hz sequences are segmented into **10-second windows** (`320` samples) with a **50% step** (`160` samples, 5 seconds), retaining only 100% pure single-class windows (**6,540 total**: `3,492` Baseline, `1,964` Stress, `1,084` Amusement). Representative preprocessed ECG and EDA waveforms from subject `S2` are shown in Fig. 1.

![Fig. 1: Real synchronized WESAD 10-second ECG and EDA windows from subject S2](results/Figure_1_WESAD_Signals.png)

### C. Leakage-Free Scaling and Augmentation
We store unscaled filtered windows and fit `RobustScaler`:
$$x' = \frac{x - \text{median}(x)}{Q_3 - Q_1}$$
**strictly on the 13 training subjects** inside each fold, applying the frozen parameters unchanged to validation and held-out test subjects. Training-fold windows are augmented (`4x`) with Gaussian jitter ($\sigma = 0.03$), channel-wise random scaling ($\sigma = 0.10$), and cubic-spline magnitude warping ($\sigma = 0.20$, 4 knots) applied exclusively to the training split.

### D. Multi-Scale CNN-LSTM-Attention Architecture
As illustrated in Fig. 2, our joint network (`joint_fusion`) processes `[B, 320, 4]` windows through two parallel branches:
1. **Multi-Scale Residual 1D-CNN:** Two multi-scale residual blocks (`4 -> 32` and `32 -> 64` channels) using parallel 1D convolutions with kernel sizes $k \in \{3, 7, 15\}$, `BatchNorm1d` [17], `ReLU`, `MaxPool1d(2)`, and concatenated global average + max pooling projected to 64 dimensions.
2. **Stacked LSTM + Self-Attention:** Two stacked LSTM layers [12] (`input_size=4`, `hidden_size=64`, inter-layer dropout `0.25` [18]) output $H \in \mathbb{R}^{B \times 320 \times 64}$, followed by additive scalar self-attention [15]:
   $$e_t = w_2^\top \tanh(W_1 h_t + b_1), \qquad \alpha_t = \frac{\exp(e_t)}{\sum_{k=1}^{T} \exp(e_k)}, \qquad c = \sum_{t=1}^{T} \alpha_t h_t$$
3. **Fusion & Classifier:** The 64-dim CNN vector and 64-dim attention context vector are concatenated (`128`-dim) and passed through `Linear(128, 64) -> LayerNorm -> ReLU -> Dropout(0.4) -> Linear(64, 3)`. Training minimizes class-weighted cross-entropy loss using `AdamW` [19] (`lr = 1e-3`, `weight_decay = 1e-3`) with `ReduceLROnPlateau` and early stopping (`patience = 8`, max `35` epochs).

![Fig. 2: Multi-Scale CNN-LSTM-Attention architecture](results/Figure_2_Architecture.png)

### E. Nested LOSO and Contiguous Class-Weighted Personalization
* **Stage 1 (Nested LOSO):** For each held-out test subject $s_i$ ($i=0,\dots,14$), subject $s_{(i+1)\bmod 15}$ serves as an independent validation fold for LR scheduling and early stopping, while the remaining 13 subjects form the training set. The best validation checkpoint is evaluated **once** on $s_i$.
* **Stage 2 (Contiguous Non-Overlapping Calibration):** Within each condition of target subject $s_i$, calibration uses the earliest $r \in \{5\%, 10\%, 20\%\}$ of chronological windows, while evaluation strictly uses windows with $t_{\text{start}} \ge t_{\text{end}}(20\% \text{ boundary})$, guaranteeing **zero sample overlap** (`1,287` calibration windows at 20%; `5,208` unseen evaluation windows). To avoid minority `Amusement` collapse and small-set overfitting during calibration, fine-tuning uses smoothed inverse-frequency class weights ($\sqrt{w_c}$), light `3x` calibration augmentation (`jitter` $\sigma=0.02$, `scaling` $\sigma=0.05$), and `AdamW` (`lr = 5e-4`, `weight_decay = 5e-3`) with cosine annealing over 20 epochs. We compare `head_only`, `frozen_cnn`, and `full_unfrozen` adaptation, and additionally report 5-window median smoothing (`kernel_size=5`).

---

## IV. Experimental Results

### A. Subject-Independent Nested LOSO & Architecture Ablation
Fig. 3 shows mean ± SD training and validation curves across all 15 nested-LOSO folds for `joint_fusion`, and Table I reports the 5-variant architectural ablation (`N = 6,540`). Notably, under uncalibrated subject-independent LOSO, isolating cardiac (`ECG + HR`) and electrodermal (`EDA + Phasic`) streams (`dual_no_attn`: **61.89%**, `dual_stream`: **61.52%**) outperforms single-modality models (`55.81%`, `57.44%`) and joint 4-channel fusion (`55.16%`), because joint early convolutions mix raw subject HR/EDA offsets prior to calibration.

![Fig. 3: Mean +/- SD training and validation curves across 15 Nested-LOSO folds](results/Figure_3_Training_Curves.png)

**Table I. Architecture Ablation Under Leakage-Free Nested LOSO (4 Channels, N = 6,540 Windows)**

| Model Variant | Mean Fold Acc (%) | Pooled Acc (%) | Pooled Macro-F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: |
| ECG + HR Only (Multi-Scale CNN) | 55.81 ± 22.15 | 55.87 | 0.5175 | 0.5763 |
| EDA + Phasic Only (LSTM + Attn) | 57.44 ± 17.08 | 57.35 | 0.4842 | 0.5674 |
| Joint Hybrid (`joint_fusion`) | 55.16 ± 13.68 | 55.23 | 0.5266 | 0.5701 |
| Dual-Stream Isolated (`dual_stream`) | 61.52 ± 18.08 | 61.65 | 0.5320 | 0.6106 |
| **Dual-Stream Isolated (No Attn)** | **61.89 ± 18.04** | **61.94** | **0.5543** | **0.6265** |

### B. Contiguous Non-Overlapping Personalization Results
Table II summarizes calibration budgets and layer-freezing ablations on the `5,208` held-out chronological evaluation windows. Once the model is calibrated on the user's earliest 20% contiguous segment, updating all layers (`full_unfrozen_20pct`) enables both the multi-scale convolutional filters (and `BatchNorm1d` statistics) and LSTM-attention layers to adapt to the user's resting heart rate and tonic EDA level—jumping **+24.94 percentage points** from **55.53% ± 13.82%** to **80.47% ± 15.92%** (**80.59%** pooled raw; **81.51%** with 5-window temporal smoothing; Wilcoxon $p = 0.000122$), with pooled Macro-F1 rising from **0.5300** to **0.7841** (**0.7912** smoothed).

**Table II. Contiguous Non-Overlapping Calibration Budget and Freezing Ablation (N_eval = 5,208)**

| Configuration | Mean Fold Acc (%) | Pooled Acc (%) | Pooled Macro-F1 | Weighted F1 | Wilcoxon $p$ vs. Generic |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Generic Base (0% Calib) | 55.53 ± 13.82 | 55.59 | 0.5300 | 0.5763 | — |
| Frozen-CNN (5% Calib) | 62.80 ± 18.15 | 62.98 | 0.6102 | 0.6539 | 0.2769 |
| Frozen-CNN (10% Calib) | 69.46 ± 21.44 | 69.74 | 0.6766 | 0.7138 | 0.0353 |
| Head-Only (CNN+LSTM Frozen, 20%) | 72.46 ± 16.49 | 72.60 | 0.6989 | 0.7410 | 0.0012 |
| Frozen-CNN (20% Calib) | 74.91 ± 18.61 | 75.10 | 0.7315 | 0.7663 | 0.0006 |
| **Full-Unfrozen (20% Calib)** | **80.47 ± 15.92** | **80.59** | **0.7841** | **0.8166** | **0.000122** |
| **Full-Unfrozen (20% + 5-Win Smooth)** | — | **81.51** | **0.7912** | — | — |

Per-class metrics (Table III) and confusion matrices (Fig. 4) highlight strong gains across all three classes: `Stress` achieves **0.9417 F1** (`99.36%` precision, `89.50%` recall), `Baseline` achieves **0.8143 F1** (`77.55%` recall), and `Amusement` recall jumps from `37.73%` (generic LOSO) to **74.24%** (**0.5962 F1**).

**Table III. Per-Class Evaluation on Held-Out Contiguous Windows (N_eval = 5,208)**

| Class (Support) | Generic Precision | Generic Recall | Generic F1 | Personalized Precision | Personalized Recall | Personalized F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (2,788) | 0.6870* | 0.4771* | 0.5631* | 0.8573 | 0.7755 | 0.8143 |
| Stress (1,562) | 0.7192* | 0.7826* | 0.7496* | 0.9936 | 0.8950 | 0.9417 |
| Amusement (858) | 0.2068* | 0.3773* | 0.2671* | 0.4980 | 0.7424 | 0.5962 |
| **Macro Avg** | — | — | **0.5300** | **0.7830** | **0.8043** | **0.7841** |
| **Weighted Avg** | — | — | **0.5763** | **0.8390** | **0.8059** | **0.8166** |

*\*Per-class P/R/F1 from full 6,540-window Nested-LOSO (`joint_fusion`); macro/weighted generic averages on the 5,208 eval subset are 0.5300 / 0.5763.*

![Fig. 4: Confusion matrices for Generic Nested-LOSO (N=6,540) and Personalized Full-Unfrozen 20% (N=5,208)](results/Figure_4_Confusion_Matrices.png)

Figs. 5 and 6 show the ablation comparisons and per-subject trajectories across all 15 subjects: 14 of 15 subjects improve after calibration (e.g., `S10: 39.9% -> 94.4%`, `S9: 35.3% -> 93.4%`, `S5: 51.3% -> 88.3%`, `S4: 44.8% -> 85.8%`, `S16: 74.5% -> 100.0%`), driving $p = 0.000122$. Fig. 7 displays real one-vs-rest ROC curves (`Baseline AUC = 0.890`, `Stress AUC = 0.996`, `Amusement AUC = 0.891`) and stress-probability calibration reliability.

![Fig. 5: Architecture ablation and contiguous calibration budget/freezing ablation](results/Figure_5_Ablation_Comparison.png)

![Fig. 6: Per-subject Generic vs. Personalized accuracy across 15 WESAD subjects](results/Figure_6_Subject_Personalization.png)

![Fig. 7: One-vs-Rest ROC curves and empirical calibration reliability diagram](results/Figure_7_ROC_and_Calibration.png)

---

## V. Discussion

### A. Impact of Derived Physiological Channels & Leakage-Free Validation
Adding ECG-derived heart rate (`BPM`) and DC-invariant phasic EDA (`0.05–1.5 Hz`) alongside bandpass ECG and low-pass EDA raises personalized `Amusement` recall to **74.24%** (`AUC = 0.891`) and `Stress` F1 to **0.9417** (`AUC = 0.996`) under strictly non-overlapping chronological splits. Meanwhile, keeping all scaling strictly inside training folds and isolating validation subjects in nested LOSO exposes realistic uncalibrated performance (`55.16%–61.89%`), proving that previously reported >95% numbers on shuffled overlapping windows reflect temporal leakage rather than true generalization.

### B. Full-Network vs. Frozen-CNN Adaptation Over 4 Channels
With 4 channels carrying subject-specific HR and tonic EDA magnitudes, `full_unfrozen_20pct` (**80.47%**, $p = 0.000122$) outperforms `frozen_cnn_20pct` (**74.91%**) and `head_only_20pct` (**72.46%**), because allowing multi-scale `BatchNorm1d` statistics and spatial filters to recalibrate—while guarding against overfitting via smoothed class weights, 3x calibration augmentation, and cosine LR decay—anchors both cardiac and electrodermal baselines simultaneously.

### C. Literature Context & Limitations
Table IV compares our leakage-free `ECG + EDA` results against published WESAD 3-class benchmarks (noting Schmidt et al. [9] and Bobade & Vani [13] used all chest/wrist sensors). Key limitations remain: WESAD covers only 15 young laboratory subjects, chest ECG (700 Hz) differs from wrist PPG on commercial smartwatches, and collecting labeled calibration segments for all three states introduces onboarding friction—motivating future work on wrist-only `BVP + EDA + ACC` streams and unsupervised baseline-only adaptation.

**Table IV. Comparison with Published WESAD 3-Class Benchmarks**

| Study | Modalities Used | Evaluation Protocol | 3-Class Accuracy (%) |
| :--- | :--- | :--- | :---: |
| Schmidt et al. [9] (2018) | All chest (AdaBoost + hand-crafted features) | LOSO | 80.34 |
| Bobade & Vani [13] (2020) | All chest + wrist modalities (ANN) | Subject-dependent / k-fold | 84.32 |
| Hssayeni & Ghoraani [14] (2021) | Chest physiological + motion (1D-CNN) | LOSO | 79.00 |
| **Proposed Generic (`dual_no_attn`)** | **Chest ECG + Wrist EDA (4 channels)** | **Nested LOSO (Training-only scaler)** | **61.89** |
| **Proposed Personalized (`full_unfrozen`)** | **Chest ECG + Wrist EDA (4 channels)** | **20% Contiguous Non-Overlapping Calib** | **80.59 (81.51 smoothed)** |

---

## VI. Conclusion

This work presented a Multi-Scale CNN-LSTM-Attention framework over four physiological channels derived strictly from chest ECG and wrist EDA (`ECG`, `HR`, `EDA`, `Phasic EDA`), evaluated under strict leakage-free validation on WESAD. Under nested LOSO, isolating cardiac and electrodermal pathways reaches **61.89% ± 18.04%**, whereas full-network class-weighted cosine-LR calibration on a strictly non-overlapping 20% chronological prefix lifts accuracy by **+24.94 percentage points** to **80.47% ± 15.92%** (**80.59%** pooled raw, **81.51%** 5-window smoothed, **0.7841 / 0.7912** Macro-F1, Wilcoxon $p = 0.000122$), achieving **0.9417** `Stress` F1 and **74.24%** `Amusement` recall.

---

## References

[1] A. Díaz-García et al., "Positive and negative affect schedule (PANAS): Psychometric properties of the online Spanish version in a clinical sample with emotional disorders," *BMC Psychiatry*, vol. 20, no. 1, p. 56, Dec. 2020.

[2] P. J. Bota, C. Wang, A. L. N. Fred, and H. Plácido da Silva, "A review, current challenges, and future possibilities on emotion recognition using machine learning and physiological signals," *IEEE Access*, vol. 7, pp. 140990–141020, 2019.

[3] L. Shu et al., "A review of emotion recognition using physiological signals," *Sensors*, vol. 18, no. 7, p. 2074, Jun. 2018.

[4] A. Dzedzickis, A. Kaklauskas, and V. Bucinskas, "Human emotion recognition: Review of sensors and methods," *Sensors*, vol. 20, no. 3, p. 592, Jan. 2020.

[5] S. D. Kreibig, "Autonomic nervous system activity in emotion: A review," *Biol. Psychol.*, vol. 84, no. 3, pp. 394–421, Jul. 2010.

[6] J. Wijsman, B. Grundlehner, H. Liu, H. Hermens, and J. Penders, "Towards mental stress detection using wearable physiological sensors," in *Proc. Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC)*, Aug. 2011, pp. 1798–1801.

[7] A. Greco, G. Valenza, A. Lanata, E. P. Scilingo, and L. Citi, "cvxEDA: A convex optimization approach to electrodermal activity processing," *IEEE Trans. Biomed. Eng.*, vol. 63, no. 4, pp. 797–804, Apr. 2016.

[8] J. A. Healey and R. W. Picard, "Detecting stress during real-world driving tasks using physiological sensors," *IEEE Trans. Intell. Transp. Syst.*, vol. 6, no. 2, pp. 156–166, Jun. 2005.

[9] P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, and K. Van Laerhoven, "Introducing WESAD, a multimodal dataset for wearable stress and affect detection," in *Proc. 20th ACM Int. Conf. Multimodal Interact. (ICMI)*, Oct. 2018, pp. 400–408.

[10] S. Oh, J.-Y. Lee, and D. K. Kim, "The design of CNN architectures for optimal six basic emotion classification using multiple physiological signals," *Sensors*, vol. 20, no. 3, p. 866, Feb. 2020.

[11] Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," *Nature*, vol. 521, no. 7553, pp. 436–444, May 2015.

[12] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, Nov. 1997.

[13] P. Bobade and M. Vani, "Stress detection with machine learning and deep learning using multimodal physiological data," in *Proc. 2nd Int. Conf. Inventive Research in Computing Applications (ICIRCA)*, Jul. 2020, pp. 51–57.

[14] M. D. Hssayeni and B. Ghoraani, "Multi-modal physiological data fusion for affect estimation using deep learning," *IEEE Access*, vol. 9, pp. 21642–21652, Feb. 2021.

[15] A. Vaswani et al., "Attention is all you need," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 5998–6008.

[16] S. J. Pan and Q. Yang, "A survey on transfer learning," *IEEE Trans. Knowl. Data Eng.*, vol. 22, no. 10, pp. 1345–1359, Oct. 2010.

[17] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. ICML*, 2015, pp. 448–456.

[18] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," *J. Mach. Learn. Res.*, vol. 15, no. 1, pp. 1929–1958, 2014.

[19] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
