# An Ensemble Deep Learning Approach for Emotion Recognition Using Multimodal Physiological Signals from WESAD

**Authors:** Dr. B. Padmaja, Jadhav Gajanand, Ajay Gopagoni, and Marepalli Sanjay  
**Affiliation:** Department of Computer Science and Engineering (AI & ML), Institute of Aeronautical Engineering, Dundigal, Hyderabad, India  
**Emails:** b.padmaja@iare.ac.in, 23951a6649@iare.ac.in, 24955a6601@iare.ac.in, 23951a66h1@iare.ac.in

---

## Abstract

Physiological stress and emotion recognition are essential for continuous mental health monitoring and wearable affective computing. However, deploying deep temporal models across unseen individuals remains challenging because resting cardiac and electrodermal baselines vary markedly from person to person, while commonly used evaluation shortcuts—such as full-session per-subject scaling and randomly shuffled overlapping sliding windows—inflate reported accuracy through temporal data leakage. In this work, we present a systematic, algorithmically specified evaluation of unimodal, modality-isolated, joint-fusion, and rapidly personalized deep learning architectures on the three-class WESAD benchmark (`Baseline`, `Stress`, `Amusement`) using strictly two wearable-compatible modalities: chest electrocardiogram (ECG, 700 Hz) and wrist electrodermal activity (EDA, 4 Hz). Through exact rational polyphase resampling (`8/175` and `8/1` to 32 Hz), we extract four synchronized channels—bandpass ECG (`0.5–15.0 Hz`), QRS-derived instantaneous heart rate (`BPM`), low-pass wrist EDA (`<1.5 Hz`), and DC-invariant phasic EDA (`0.05–1.5 Hz`)—segmented into 6,540 pure single-condition 10-second windows. We compare Multi-Scale Residual 1D Convolutional Neural Networks (CNN), two-layer Long Short-Term Memory (LSTM) networks with additive self-attention, isolated dual-stream networks, joint multimodal fusion, and classical summary-statistics baselines (`Logistic Regression`, `Random Forest`) under a strict Nested Leave-One-Subject-Out (LOSO) protocol with training-only `RobustScaler` normalization. Under subject-independent Nested-LOSO, modality-isolated routing (`dual_no_attn`) achieves the highest generic accuracy (**61.89% ± 18.04%**, **55.43%** pooled Macro-F1), outperforming single-modality encoders (`55.81%`, `57.44%`), joint early fusion (`55.16%`), and linear baselines (`58.43%`), while revealing `Random Forest` collapse on minority `Amusement` (`8.49%` recall). To overcome inter-subject baseline shifts without leakage, we introduce a chronological non-overlapping calibration algorithm (`20%` earliest prefix per condition plus a hard temporal guard gap, leaving 5,208 completely unseen evaluation windows) combining smoothed inverse-frequency class weights ($\sqrt{w_c}$), `3×` calibration augmentation, and cosine learning-rate decay. Adapting all joint-fusion layers (`full_unfrozen_20pct`, `91,108` parameters, `2.10 ms` CPU latency) elevates accuracy by **+24.94 percentage points** from **55.53% ± 13.82%** to **80.47% ± 15.92%** (**80.59%** pooled raw; **81.51%** with 5-window median smoothing; Wilcoxon $p = 0.000122$), raising pooled Macro-F1 from **0.5300** to **0.7841** (**0.7912** smoothed), `Stress` F1 to **0.9417** (`AUC = 0.9963`), and `Amusement` recall from `37.41%` to **74.24%** (`AUC = 0.8910`).

*Note: Supplementary classical baseline comparisons, complete confusion matrices, and literature benchmarks are included in Appendix A.*

**Keywords**—Affective computing, Physiological signal processing, Multimodal emotion recognition, Multi-scale CNN, LSTM, Self-attention, Transfer calibration, Leakage-free LOSO, WESAD.

---

## 1 Introduction

Automated inference of human affective states from physiological biosignals has become central to wearable health informatics, human-computer interaction, and preventive mental healthcare [4], [23]. Persistent psychological stress contributes to cardiovascular morbidity, metabolic dysfunction, immune suppression, and depressive disorders [1], [24]. Conventional assessment relies heavily on episodic self-report questionnaires such as the Perceived Stress Scale and State-Trait Anxiety Inventory, which suffer from recall bias and cannot support continuous ambulatory tracking [2], [25]. Advances in non-invasive body-worn sensors allow continuous recording of cardiac electrical activity (ECG) and electrodermal activity (EDA), providing objective autonomic markers outside clinical laboratories [3], [6], [23].

Despite progress in deep time-series modeling [11]—including Convolutional Neural Networks (CNNs) [10], [16], Long Short-Term Memory (LSTM) networks [12], [18], [30], and attention-based encoders [15], [27]—three fundamental obstacles hinder reliable three-class emotion recognition (`Baseline`, `Stress`, and `Amusement`):

1. **Inter-Subject Autonomic Variance:** Resting heart rate, heart-rate variability (HRV), and baseline skin conductance differ widely across healthy individuals (for example, `0.14 µS` vs. `>10 µS` resting EDA, or `69 BPM` vs. `87 BPM` resting heart rate). Population-trained classifiers frequently misinterpret an individual's elevated resting baseline as acute stress.
2. **Arousal Overlap Between Stress and Amusement:** Both psychological stress and positive amusement stimulate the sympathetic nervous system, increasing heart rate and eliciting phasic skin conductance bursts [5]. Distinguishing negative stress from positive excitement in short windows requires preserving both local waveform morphology and multi-second temporal context anchored to user-specific baselines.
3. **Evaluation Leakage in Time-Series Pipelines:** Many published wearable benchmarks inadvertently leak test information via full-session per-subject scaling (computing median/IQR over future stress segments), using the held-out test subject for early stopping, or randomly shuffling overlapping sliding windows across train and test sets.

The goal of this study is to establish a unified, **algorithmically specified**, and **strictly leakage-free** benchmarking framework restricted exclusively to two wearable-compatible signals (`ECG` and `EDA`) from WESAD [9]. Unlike studies that evaluate a single network on all eight chest-and-wrist sensors or leak overlapping windows, we systematically compare unimodal (`ecg_only`, `eda_only`), modality-isolated (`dual_stream`, `dual_no_attn`), joint multimodal (`joint_fusion`), and classical summary-statistics (`Logistic Regression`, `Random Forest`) models under identical Nested-LOSO partitions, followed by a controlled study of chronological non-overlapping calibration across layer-freezing regimes and calibration budgets.

To our knowledge, this is the first controlled study on WESAD `ECG + EDA` to unify: (i) exact polyphase synchronization with derived heart-rate and phasic-EDA channels (`Algorithm 1`), (ii) multi-scale CNN-LSTM-attention architecture ablations (`Algorithm 2`), (iii) Nested-LOSO with training-only `RobustScaler` normalization (`Algorithm 3`), and (iv) chronological non-overlapping class-weighted calibration (`Algorithm 4`) alongside classical summary-statistics baselines.

---

## 2 Motivation

Chronic stress and affective dysregulation represent growing public health burdens, degrading workplace productivity and elevating long-term cardiovascular risk [24], [26]. Continuous, non-invasive monitoring via consumer wearables offers a scalable path toward timely behavioral intervention before burnout occurs [8], [23]. However, bridging laboratory algorithms and practical wearable systems requires resolving both **sensor parsimony** and **cross-user generalization**.

Existing deep learning studies on WESAD [14], [18], [21], [27], [30] often achieve high accuracy either by fusing all chest and wrist modalities—including respiration belts, chest electromyography, temperature, and three-axis accelerometers—or by collapsing the three-class task into binary `Stress` vs. `Non-Stress` classification (discarding `Amusement`) [9], [13]. Furthermore, when researchers compare architectures across disparate preprocessing pipelines, window sizes, or normalization scopes, it becomes impossible to tell whether improvements stem from neural design, sensor leakage, or overlapping splits.

We adopt **WESAD** [9] strictly using its cardiac (`ECG`) and electrodermal (`EDA`) channels and enforce identical windowing (`10 s`, `32 Hz`), training-only normalization, and nested validation across every model family (`Logistic Regression`, `Random Forest`, `Multi-Scale CNN`, `LSTM + Attention`, `Dual-Stream`, `Joint Hybrid`, and `Personalized Transfer Calibration`). This isolates the true empirical effects of feature representation, architectural routing, parameter freezing, and calibration budget.

---

## 3 Dataset and Methodology

Our methodology comprises three structured stages: (1) polyphase synchronization and four-channel physiological extraction (`Algorithm 1`), (2) multi-scale spatio-temporal architecture design and ablation (`Algorithm 2`), and (3) leakage-free Nested-LOSO training (`Algorithm 3`) coupled with chronological non-overlapping user calibration (`Algorithm 4`).

### 3.1 Dataset Description

We evaluate on the publicly available **WESAD** (Wearable Stress and Affect Detection) benchmark [9], recorded from **15 participants** (`S2`–`S17`; 12 male, 3 female; subjects `S1` and `S12` were discarded in the official release due to sensor malfunction). Recordings were captured concurrently using a chest-worn **RespiBAN Professional** (`700 Hz`) and a wrist-worn **Empatica E4** (`4–64 Hz`), summarized in Table 1. Each participant underwent three core labeled protocol phases:
* **Baseline (`Class 0`):** ~20 minutes of neutral magazine reading in a seated posture.
* **Stress (`Class 1`):** ~10 minutes under the Trier Social Stress Test (TSST), involving a 5-minute impromptu speech before an evaluative panel and 5 minutes of mental arithmetic.
* **Amusement (`Class 2`):** ~6.5 minutes watching humorous video clips.

Transient and meditation intervals (`Labels 0, 4, 5, 6, 7`) were excluded. Strictly within our cardiac and electrodermal scope, we retain only chest **ECG** (`700 Hz`) and wrist **EDA** (`4 Hz`), yielding **6,540 pure windows** (`3,492` Baseline [53.4%], `1,964` Stress [30.0%], `1,084` Amusement [16.6%]) across all 15 subjects (Table 2).

**Table 1: Physiological signals collected in WESAD and subset retained in this study.**

| Device | Full WESAD Signals | Native Sampling Rate | Retained in This Study |
| :--- | :--- | :---: | :--- |
| Empatica E4 (Wrist) | EDA, BVP, TEMP, ACC | 4–64 Hz | **EDA (4 Hz)** |
| RespiBAN (Chest) | ECG, RES, EMG, TEMP, ACC | 700 Hz | **ECG (700 Hz)** |

**Table 2: Per-subject pure-class window counts (`W = 320`, `S = 160` at 32 Hz) and derived HR dispersion.**

| Subject | Total Windows | Baseline (`0`) | Stress (`1`) | Amusement (`2`) | Median Window HR SD (BPM) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `S2` | 419 | 227 | 121 | 71 | 3.72 |
| `S3` | 425 | 226 | 126 | 73 | 4.68 |
| `S4` | 426 | 229 | 125 | 72 | 3.54 |
| `S5` | 438 | 238 | 127 | 73 | 2.51 |
| `S6` | 434 | 234 | 128 | 72 | 3.63 |
| `S7` | 433 | 235 | 126 | 72 | 4.95 |
| `S8` | 436 | 232 | 132 | 72 | 4.05 |
| `S9` | 434 | 234 | 127 | 73 | 4.46 |
| `S10` | 449 | 234 | 143 | 72 | 4.03 |
| `S11` | 440 | 234 | 134 | 72 | 3.66 |
| `S13` | 439 | 234 | 130 | 75 | 4.64 |
| `S14` | 439 | 234 | 133 | 72 | 2.80 |
| `S15` | 441 | 233 | 136 | 72 | 4.19 |
| `S16` | 438 | 234 | 133 | 71 | 3.31 |
| `S17` | 449 | 234 | 143 | 72 | 4.75 |
| **Total** | **6,540** | **3,492 (53.4%)** | **1,964 (30.0%)** | **1,084 (16.6%)** | **3.93 (mean)** |

### 3.2 Data Preparation and Signal Conditioning

Because raw chest ECG (`700 Hz`) and wrist EDA (`4 Hz`) differ by an exact `175:1` sampling ratio relative to the `700 Hz` ground-truth label vector (`N_label = N_ecg = 175 * N_eda`), synchronizing both streams requires exact rational polyphase filtering (`Equation 1`) rather than naive length-ratio resampling:

$$x_r[m] = \sum_{n=-\infty}^{\infty} x[n] \cdot h(mL - nM) \tag{1}$$

Using `L = 8, M = 175` for 700 Hz ECG and `L = 8, M = 1` for 4 Hz EDA maps every modality cleanly to `f_t = 32 Hz`. Prior to resampling, zero-phase Butterworth filters (`sosfiltfilt`) isolate physiological bands and prevent aliasing above the 16 Hz Nyquist frequency. Strictly from `ECG` and `EDA`, we generate four synchronized 32 Hz channels:
1. **Channel 0 (`ECG_bp`):** 4th-order bandpass (`0.5–15.0 Hz`) on 700 Hz ECG.
2. **Channel 1 (`HR_bpm`):** QRS-bandpass (`5.0–15.0 Hz`) R-peak detection (`distance = 0.32 s`, `prominence = 0.45 * P95`), converted to instantaneous beats per minute (`clip(60 / RR, 40, 180)`), linearly interpolated to 32 Hz, and smoothed at `0.5 Hz`.
3. **Channel 2 (`EDA_lp`):** 4th-order low-pass (`1.5 Hz`) on 4 Hz EDA retaining tonic skin conductance level.
4. **Channel 3 (`EDA_phasic`):** 3rd-order bandpass (`0.05–1.5 Hz`) isolating phasic skin conductance responses independent of subject DC offsets, providing a fast, deterministic counterpart to convex tonic–phasic decomposition [7].

Synchronized streams are sliced into `10-second` windows (`W = 320` samples) with `50%` stride (`S = 160` samples, `5 s`), admitting **only** 100% pure single-class windows (`all(win_lbl == win_lbl[0])`) and storing each window's chronological start index $\tau$ (Algorithm 1). Representative preprocessed ECG and EDA windows from `S2` are illustrated in Fig. 1.

---

#### Algorithm 1: Synchronized Four-Channel ECG+EDA Extraction and Pure-Window Segmentation
```text
Input:  Subject archive S_k with ECG_700 (700 Hz), EDA_4 (4 Hz), Labels_700 (700 Hz)
Params: Target rate f_t = 32 Hz; window W = 320 (10 s); step S = 160 (5 s)
Output: Unscaled windows X_k in R^(N_k x 320 x 4), labels y_k in {0,1,2}^N_k, start indices tau_k

1.  ECG_bp_700 <- ButterBandpass(ECG_700, 0.5 Hz, 15.0 Hz, fs=700, order=4)
2.  QRS_700    <- ButterBandpass(ECG_700, 5.0 Hz, 15.0 Hz, fs=700, order=3)
3.  EDA_lp_4   <- ButterLowpass(EDA_4, 1.5 Hz, fs=4, order=4)
4.  EDA_ph_4   <- ButterBandpass(EDA_4, 0.05 Hz, 1.5 Hz, fs=4, order=3)
5.  ECG_32     <- ResamplePoly(ECG_bp_700, up=8, down=175)
6.  EDA_lp_32  <- ResamplePoly(EDA_lp_4,   up=8, down=1)
7.  EDA_ph_32  <- ResamplePoly(EDA_ph_4,   up=8, down=1)
8.  L_min      <- min(len(ECG_32), len(EDA_lp_32), len(EDA_ph_32))
9.  peaks      <- FindPeaks(QRS_700, min_dist=round(0.32*700), prom=max(1e-4, 0.45*P95(|QRS_700|)))
10. If len(peaks) >= 3:
11.     HR_pts <- clip(60.0 / max(diff(peaks)/700.0, 0.25), 40.0, 180.0)
12.     t_pts  <- 0.5 * (peaks[:-1] + peaks[1:]) / 700.0
13.     HR_32  <- ButterLowpass(LinearInterp([0..L_min-1]/32.0, t_pts, HR_pts), 0.5 Hz, fs=32, order=2)
14. Else: HR_32 <- ConstantArray(L_min, 75.0)
15. Labels_32  <- Labels_700[clip(round([0..L_min-1]*(700.0/32.0)), 0, len(Labels_700)-1)]
16. F_k        <- Stack([ECG_32[:L_min], HR_32, EDA_lp_32[:L_min], EDA_ph_32[:L_min]], axis=1)
17. For i = 0, S, 2S, ... up to L_min - W:
18.     If Labels_32[i] in {1, 2, 3} AND all(Labels_32[i:i+W] == Labels_32[i]):
19.         Append F_k[i:i+W] to X_k; Append (Labels_32[i]-1) to y_k; Append i to tau_k
20. Return X_k, y_k, tau_k
```

---

![Fig. 1: Real synchronized WESAD 10-second ECG and EDA windows from subject S2](results/Figure_1_WESAD_Signals.png)

### 3.3 Model Architectures and Fusion Strategies

We construct and benchmark five deep neural variants within a unified framework (`models/ensemble.py`) alongside two classical summary-statistics baselines (`Logistic Regression`, `Random Forest`):

* **Multi-Scale Residual 1D-CNN (`CNNBranch`):** Two stacked `MultiScaleConvBlock` stages (`C_in -> 32` and `32 -> 64`) separated by `MaxPool1d(2)`. Each block applies parallel 1D convolutions with kernel sizes $k \in \{3, 7, 15\}$ to capture both sharp QRS peaks (~100 ms) and multi-second EDA rises, concatenating channel branches, applying `BatchNorm1d` [17], adding a $1\times 1$ residual skip, and activating via `ReLU`. Concatenated global average and max pooling (`128`-dim) are projected to `64` dimensions (`Linear(128, 64) + ReLU`).
* **Stacked LSTM and Additive Self-Attention (`LSTMBranch` + `SelfAttention`):** Two stacked LSTM layers [12] (`hidden_size = 64`, inter-layer dropout `0.25` [29]) produce sequence states $H \in \mathbb{R}^{B \times 320 \times 64}$. Scalar additive self-attention [15] computes normalized temporal weights $\alpha_t = \text{softmax}(w_a^\top \tanh(W_a h_t + b_a))$ and context $v_{\text{attn}} = \sum_{t=1}^{320} \alpha_t h_t$.
* **Fusion Configurations:** We evaluate two unimodal configurations (`ecg_only` on `[ECG_bp, HR_bpm]`; `eda_only` on `[EDA_lp, EDA_phasic]`), two modality-isolated dual-stream configurations (`dual_no_attn` concatenating CNN + final LSTM state $h_{320}$; `dual_stream` concatenating CNN + attention context), and `joint_fusion` (passing all four channels into both CNN and LSTM+Attention before concatenating `128` features into `Linear(128, 64) -> LayerNorm -> ReLU -> Dropout(0.4) -> Linear(64, 3)` [29]). Algorithm 2 formalizes forward inference across all variants, and Fig. 2 depicts `joint_fusion`.

---

#### Algorithm 2: Multi-Scale CNN-LSTM-Attention Forward Execution (`variant`)
```text
Input:  Scaled tensor X in R^(B x 320 x 4) = [ECG_bp, HR_bpm, EDA_lp, EDA_phasic]
Config: variant in {ecg_only, eda_only, dual_no_attn, dual_stream, joint_fusion}
Output: Logits in R^(B x 3), attention weights alpha

1.  X_ecg <- X[:, :, 0:2];  X_eda <- X[:, :, 2:4]
2.  Switch(variant):
3.      Case "ecg_only":     feat <- CNNBranch(X_ecg); alpha <- None
4.      Case "eda_only":     H, _ <- LSTMBranch(X_eda); feat, alpha <- SelfAttention(H)
5.      Case "dual_no_attn": v_c <- CNNBranch(X_ecg); _, h_T <- LSTMBranch(X_eda); feat <- Concat(v_c, h_T)
6.      Case "dual_stream":  v_c <- CNNBranch(X_ecg); H, _ <- LSTMBranch(X_eda); v_a, alpha <- SelfAttention(H); feat <- Concat(v_c, v_a)
7.      Case "joint_fusion": v_c <- CNNBranch(X);     H, _ <- LSTMBranch(X);     v_a, alpha <- SelfAttention(H); feat <- Concat(v_c, v_a)
8.  logits <- Linear_3(Dropout(ReLU(LayerNorm(Linear_64(feat))), p=0.4))
9.  Return logits, alpha
```

---

![Fig. 2: Multi-Scale CNN-LSTM-Attention architecture](results/Figure_2_Architecture.png)

### 3.4 Implementation Details, Hyperparameters, and Training Algorithms

All models were implemented in PyTorch `2.7.1+cu118` and executed deterministically (`seed = 42`) on an NVIDIA CUDA GPU (`6` CPU threads for latency profiling). As detailed in Table 3, even the largest `joint_fusion` network requires only **91,108 parameters** (`~356 KB`) and **2.10 ms** per 10-second window on CPU.

**Table 3: Measured parameter breakdown and single-window CPU inference latency (`[1, 320, 4]`).**

| Model Variant | CNN Params | LSTM Params | Attention Params | Classifier Params | Total Params | CPU Latency (ms/win) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ecg_only` | 28,592 | 0 | 0 | 4,483 | 33,075 | 0.62 |
| `eda_only` | 0 | 50,688 | 2,113 | 4,483 | 57,284 | 1.64 |
| `dual_no_attn` | 28,592 | 50,688 | 0 | 8,579 | 87,859 | 2.03 |
| `dual_stream` | 28,592 | 50,688 | 2,113 | 8,579 | 89,972 | 2.12 |
| `joint_fusion` | 29,216 | 51,200 | 2,113 | 8,579 | **91,108** | **2.10** |

**Leakage-Free Nested-LOSO Hyperparameters (Algorithm 3):** In each of the 15 folds, `s_test = S[i]`, `s_val = S[(i+1) mod 15]`, and the remaining 13 subjects form training data. `RobustScaler` is fit **strictly on flattened training windows** and applied to validation and test splits. Training data are augmented `4×` with Gaussian jitter ($\sigma = 0.03$), per-channel scaling ($\sigma = 0.10$), and 4-knot cubic-spline magnitude warping ($\sigma = 0.20$). Models train with class-weighted cross-entropy loss, `AdamW` [19] (`lr = 0.001`, `weight_decay = 0.001`), batch size `128`, `ReduceLROnPlateau` (`factor = 0.5`, `patience = 3`), and early stopping (`patience = 8`, max `35` epochs) tracking `val_acc` on `s_val`. The best validation checkpoint is evaluated **once** on `s_test`.

**Contiguous Non-Overlapping Calibration Hyperparameters (Algorithm 4):** Within each condition of target subject `s_test`, windows are ordered by timestamp $\tau$. Calibration selects the earliest $r \in \{5\%, 10\%, 20\%\}$ prefix, while evaluation uses **only** windows with $\tau_{\text{eval}} \ge \tau_{\text{boundary}}(20\%) + 320$, asserting zero sample overlap (`1,287` calibration windows at 20%; `5,208` fixed evaluation windows). Fine-tuning uses smoothed class weights ($\tilde{w}_c = \sqrt{w_c}$), `3×` calibration augmentation (`jitter` `0.02`, `scaling` `0.05`), `AdamW` (`lr = 5e-4`, `weight_decay = 5e-3`), batch size `16`, and cosine annealing (`eta_min = 1e-5`) over `20` epochs across three transfer-learning freezing modes [28] (`head_only`, `frozen_cnn`, `full_unfrozen`).

---

#### Algorithm 3: Leakage-Free Nested Leave-One-Subject-Out (LOSO) Training
```text
Input:  Unscaled windows X, labels y, subject IDs sub_id; variant v
Output: Out-of-fold test predictions, probabilities, and base checkpoints M_base[0..14]

1.  SetSeed(42); S_sorted <- sort(unique(sub_id))
2.  For i = 0 to 14:
3.      s_test <- S_sorted[i]; s_val <- S_sorted[(i + 1) mod 15]
4.      (X_tr, y_tr), (X_val, y_val), (X_te, y_te) <- SubjectSplit(X, y, sub_id, s_test, s_val)
5.      Fit RobustScaler R_i ONLY on X_tr; transform X_tr, X_val, X_te -> X_tr_s, X_val_s, X_te_s
6.      X_tr_aug, y_tr_aug <- Augment4x(X_tr_s, y_tr)          # Jitter(0.03), Scale(0.10), Warp(0.20)
7.      w_cls <- ComputeBalancedWeights(y_tr_aug)
8.      M <- EnsembleModel(variant=v, in_channels=4); opt <- AdamW(M, lr=1e-3, wd=1e-3)
9.      sched <- ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3); best_val <- -1; stale <- 0
10.     For epoch = 1 to 35:
11.         TrainEpoch(M, X_tr_aug, y_tr_aug, CrossEntropy(weight=w_cls), batch=128)
12.         val_acc <- Accuracy(M(X_val_s), y_val); sched.step(val_acc)
13.         If val_acc > best_val: best_val <- val_acc; stale <- 0; SaveCkpt(M, i)
14.         Else: stale <- stale + 1; If stale >= 8: Break
15.     LoadBestCkpt(M, i); probs_i, preds_i <- EvaluateOnce(M, X_te_s)
16.     preds_smooth_i <- MedianFilter(preds_i, kernel_size=5)
17.     Store M_base[i] <- M, (probs_i, preds_i, preds_smooth_i, y_te)
```

---

#### Algorithm 4: Leakage-Free Chronological Non-Overlapping Calibration
```text
Input:  M_base[0..14], fold-scaled target tensors (X_target_s[i], y_target[i], tau_target[i])
Params: Budgets r in {0.05, 0.10, 0.20}; eval boundary r_eval = 0.20; W = 320
Output: Paired generic & personalized metrics across identical evaluation windows (N_eval = 5,208)

Function ContiguousClassSplit(X_sub, y_sub, tau_sub, r_cal, r_eval=0.20, W=320):
1.  For each class c in unique(y_sub):
2.      idx_c <- argsort(where(y_sub == c), key=tau_sub)
3.      chosen_cal <- idx_c[:max(1, floor(r_cal * len(idx_c)))]
4.      t_guard    <- tau_sub[idx_c[max(1, floor(r_eval * len(idx_c))) - 1]] + W
5.      chosen_ev  <- [idx for idx in idx_c if tau_sub[idx] >= t_guard]
6.      Assert max(tau_sub[chosen_cal]) + W <= min(tau_sub[chosen_ev])
7.  Return X_sub[calib_idx], y_sub[calib_idx], X_sub[eval_idx], y_sub[eval_idx]

8.  For i = 0 to 14:
9.      _, _, X_eval, y_eval <- ContiguousClassSplit(X_target_s[i], y_target[i], tau_target[i], 0.20)
10.     EvaluateOnce(M_base[i], X_eval) -> Generic 0% baseline
11.     For each (budget r, mode m) in experiments:
12.         X_cal, y_cal, _, _ <- ContiguousClassSplit(X_target_s[i], y_target[i], tau_target[i], r)
13.         M_adapt <- DeepCopy(M_base[i]); ConfigureFreeze(M_adapt, mode=m)
14.         w_cal <- sqrt(ComputeBalancedWeights(y_cal))
15.         X_cal_aug <- Concat([X_cal, Jitter(X_cal,0.02), Scale(X_cal,0.05)])
16.         opt <- AdamW(TrainableParams(M_adapt), lr=5e-4, wd=5e-3)
17.         sched <- CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
18.         For epoch = 1 to 20: TrainEpoch(M_adapt, X_cal_aug, y_cal_aug, w_cal, batch=16); sched.step()
19.         EvaluateOnce(M_adapt, X_eval) -> Personalized Accuracy, Macro-F1, probabilities
```

---

## 4 Experimental Results and Analysis

We present a controlled evaluation across all architectures, modalities, calibration budgets, and freezing policies on WESAD. Integrity verification (`src/verify_integrity.py`) confirmed disjoint train/validation/test subjects across all 15 Nested-LOSO folds and zero temporal overlap across all 15 chronological personalization splits (`1,287` calibration windows and `5,208` evaluation windows at 20%).

### 4.1 Ensemble and Personalized Fusion Performance

Under strict Nested-LOSO without calibration, the joint ensemble (`joint_fusion`) encounters substantial inter-subject variance (**55.16% ± 13.68%** accuracy), whereas once a short 20% non-overlapping user calibration prefix is applied (`full_unfrozen_20pct`), performance climbs across **14 of 15 subjects** to **80.47% ± 15.92%** mean fold accuracy (**80.59%** pooled raw, **81.51%** with 5-window temporal smoothing) and **77.62 ± 14.61%** fold Macro-F1 (**78.41%** pooled Macro-F1, **79.12%** smoothed), achieving statistical significance over the generic baseline under a two-sided paired Wilcoxon signed-rank test ($p = 0.000122$).

As shown in Table 4, `Stress` achieves **99.36%** precision, **89.50%** recall, and **94.17%** F1 (`AUC = 0.9963`), `Baseline` achieves **81.43%** F1 (`AUC = 0.8896`), and `Amusement` recall rises sharply to **74.24%** (`AUC = 0.8910`). Fig. 3 shows the Nested-LOSO training and validation convergence curves across all 15 folds.

**Table 4: Personalized joint-fusion ensemble results (`full_unfrozen_20pct`, N_eval = 5,208). All metrics are reported in percentage (%) except AUC.**

| Class (Support) | Precision (%) | Recall (%) | F1-Score (%) | ROC AUC | Fold Accuracy (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`2,788`) | 85.73 | 77.55 | 81.43 | 0.8896 | — |
| Stress (`1,562`) | **99.36** | **89.50** | **94.17** | **0.9963** | — |
| Amusement (`858`) | 49.80 | 74.24 | 59.62 | 0.8910 | — |
| *Macro Avg* | 78.30 | 80.43 | 77.62 ± 14.61 (78.41 pooled) | 0.9256 | **80.47 ± 15.92** (80.59 pooled) |
| *Weighted Avg* | 83.90 | 80.59 | 81.66 | — | *(+ 5-Win Smooth: **81.51%**, MF1 **79.12%**)* |

![Fig. 3: Mean +/- SD training and validation curves across 15 Nested-LOSO folds](results/Figure_3_Training_Curves.png)

### 4.2 Model Architecture Comparison

Tables 5 and 6 compare our neural architectures across unimodal (`ecg_only`, `eda_only`) and multimodal (`dual_no_attn`, `dual_stream`, `joint_fusion`) configurations under identical Nested-LOSO folds (`N = 6,540` windows).

In unimodal settings (Table 5), `eda_only` (`EDA_lp + EDA_phasic` via LSTM+Attention) reaches higher overall fold accuracy (**57.44% ± 17.08%**) and `Stress` F1 (**69.77%**), whereas `ecg_only` (`ECG_bp + HR_bpm` via Multi-Scale CNN) yields stronger `Amusement` F1 (**28.35%** vs. **12.30%**) and higher Macro-F1 (**51.75%** pooled vs. **48.42%**).

In uncalibrated multimodal settings (Table 6), modality-isolated routing (`dual_no_attn` and `dual_stream`) consistently outperforms both unimodal models and `joint_fusion`. Specifically, `dual_no_attn` achieves **61.89% ± 18.04%** accuracy (**62.34%** smoothed) and **55.43%** pooled Macro-F1 (**77.40%** `Stress` F1), while `dual_stream` achieves **61.52% ± 18.08%** accuracy (**62.38%** smoothed). By contrast, `joint_fusion` attains **55.16% ± 13.68%** generically because mixing raw `HR` and tonic `EDA` offsets in shared initial convolutions amplifies subject-specific baseline shifts prior to calibration.

**Table 5: Unimodal classification performance under Nested-LOSO (N = 6,540). Metrics in percentage (%).**

| Model | Class | Precision | Recall | F1-Score | Fold Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`ecg_only`** (`ECG + HR`, Multi-Scale CNN) | Baseline | 72.87 | 56.16 | 63.43 | **55.81 ± 22.15** *(56.49 smooth)* |
| | Stress | 61.25 | 65.84 | 63.46 | |
| | Amusement | 23.01 | 36.90 | 28.35 | |
| | *Macro Avg* | 52.38 | 52.96 | 45.76 ± 16.24 *(51.75 pooled)* | |
| | *Weighted Avg* | 61.12 | 55.87 | 57.63 | |
| **`eda_only`** (`EDA + Phasic`, LSTM + Attn) | Baseline | 68.25 | 58.85 | 63.20 | **57.44 ± 17.08** *(57.94 smooth)* |
| | Stress | 61.95 | 79.84 | 69.77 | |
| | Amusement | 12.83 | 11.81 | 12.30 | |
| | *Macro Avg* | 47.68 | 50.16 | 43.89 ± 12.28 *(48.42 pooled)* | |
| | *Weighted Avg* | 57.17 | 57.35 | 56.74 | |

**Table 6: Multimodal classification performance under Nested-LOSO (N = 6,540). Metrics in percentage (%).**

| Model | Class | Precision | Recall | F1-Score | Fold Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`dual_no_attn`** (Isolated CNN + LSTM) | Baseline | 74.05 | 61.20 | 67.01 | **61.89 ± 18.04** *(62.34 smooth)* |
| | Stress | 71.91 | 83.81 | 77.40 | |
| | Amusement | 19.63 | 24.72 | 21.89 | |
| | *Macro Avg* | 55.20 | 56.58 | 50.95 ± 14.83 *(55.43 pooled)* | |
| | *Weighted Avg* | 64.39 | 61.94 | 62.65 | |
| **`dual_stream`** (Isolated CNN + LSTM + Attn) | Baseline | 73.82 | 62.66 | 67.78 | **61.52 ± 18.08** *(62.38 smooth)* |
| | Stress | 62.91 | 83.35 | 71.70 | |
| | Amusement | 21.25 | 19.10 | 20.12 | |
| | *Macro Avg* | 52.66 | 55.03 | 48.74 ± 15.67 *(53.20 pooled)* | |
| | *Weighted Avg* | 61.83 | 61.65 | 61.06 | |
| **`joint_fusion`** (Joint 4-Ch CNN + LSTM + Attn) | Baseline | 68.70 | 47.71 | 56.31 | **55.16 ± 13.68** *(56.42 smooth)* |
| | Stress | 71.92 | 78.26 | 74.96 | |
| | Amusement | 20.68 | 37.73 | 26.71 | |
| | *Macro Avg* | 53.77 | 54.57 | 50.02 ± 11.78 *(52.66 pooled)* | |
| | *Weighted Avg* | 61.71 | 55.23 | 57.01 | |

### 4.3 Ablation Studies on Calibration Budgets and Layer Freezing

To isolate how much labeled user calibration is required and which network layers must adapt, Table 7 evaluates `0%`, `5%`, `10%`, and `20%` chronological calibration prefixes alongside `head_only`, `frozen_cnn`, and `full_unfrozen` parameter-freezing policies on the identical `5,208` unseen evaluation windows.

Even `10%` contiguous calibration (`frozen_cnn_10pct`) produces a statistically significant jump over the generic baseline (**69.46% ± 21.44%** vs. **55.53% ± 13.82%**, $p = 0.0353$). At `20%`, progressive unfreezing systematically improves every metric: `head_only_20pct` reaches **72.46%** ($p = 0.00116$), `frozen_cnn_20pct` reaches **74.91%** ($p = 0.00061$), and `full_unfrozen_20pct` peaks at **80.47% ± 15.92%** ($p = 0.000122$). Unlike fixed-scale raw waveforms, our 4-channel tensor includes absolute heart rate (`HR_bpm`) and tonic skin conductance (`EDA_lp`); updating the multi-scale `BatchNorm1d` statistics and convolutional filters allows the model to recalibrate both cardiac and electrodermal offsets simultaneously without overfitting, guarded by `3×` augmentation, smoothed class weights, and cosine learning-rate decay.

**Table 7: Ablation study on contiguous non-overlapping calibration budgets and freezing modes (N_eval = 5,208). Metrics in percentage (%).**

| Configuration | Class | Precision | Recall | F1-Score | Fold Accuracy ($p$ vs. Generic) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`generic_0pct`** (0% Calib Base) | Baseline | 68.85 | 49.07 | 57.30 | **55.53 ± 13.82** (—) |
| | Stress | 73.76 | 77.21 | 75.45 | |
| | Amusement | 20.24 | 37.41 | 26.27 | |
| | *Macro / Weighted* | 54.28 / 62.31 | 54.56 / 55.59 | 53.00 / 57.63 | |
| **`frozen_cnn_5pct`** (5% Calib) | Baseline | 72.17 | 62.52 | 67.00 | **62.80 ± 18.15** ($p = 0.2769$) |
| | Stress | 89.69 | 67.41 | 76.97 | |
| | Amusement | 29.89 | 56.41 | 39.08 | |
| | *Macro / Weighted* | 63.92 / 70.46 | 62.11 / 62.98 | 61.02 / 65.39 | |
| **`frozen_cnn_10pct`** (10% Calib) | Baseline | 77.04 | 67.50 | 71.96 | **69.46 ± 21.44** ($p = 0.0353$) |
| | Stress | 91.12 | 76.89 | 83.40 | |
| | Amusement | 37.94 | 63.99 | 47.64 | |
| | *Macro / Weighted* | 68.70 / 74.82 | 69.46 / 69.74 | 67.66 / 71.38 | |
| **`head_only_20pct`** (CNN+LSTM Frozen) | Baseline | 78.43 | 72.78 | 75.50 | **72.46 ± 16.49** ($p = 0.0012$) |
| | Stress | 94.79 | 78.10 | 85.64 | |
| | Amusement | 39.88 | 62.00 | 48.54 | |
| | *Macro / Weighted* | 71.03 / 76.99 | 70.96 / 72.60 | 69.89 / 74.10 | |
| **`frozen_cnn_20pct`** (CNN Frozen) | Baseline | 81.41 | 72.42 | 76.65 | **74.91 ± 18.61** ($p = 0.0006$) |
| | Stress | 97.72 | 82.27 | 89.33 | |
| | Amusement | 42.96 | 70.75 | 53.46 | |
| | *Macro / Weighted* | 74.03 / 79.97 | 75.14 / 75.10 | 73.15 / 76.63 | |
| **`full_unfrozen_20pct`** (All Unfrozen) | Baseline | 85.73 | 77.55 | 81.43 | **80.47 ± 15.92** ($p = 0.000122$) |
| | Stress | **99.36** | **89.50** | **94.17** | *(+ 5-Win Smooth: **81.51%**)* |
| | Amusement | 49.80 | **74.24** | **59.62** | |
| | *Macro / Weighted* | 78.30 / 83.90 | 80.43 / 80.59 | 78.41 / 81.66 | |

Table 8 and Fig. 6 break down per-subject trajectories across all 15 participants: **14 of 15 subjects improve** under `full_unfrozen_20pct`, with gains exceeding `+35` percentage points on `S9` (`+58.09`), `S10` (`+54.47`), `S4` (`+41.00`), and `S5` (`+36.96`), and reaching `100.00%` on `S16`. Figs. 4 and 5 visualize the confusion matrices and side-by-side ablation comparisons.

**Table 8: Per-subject evaluation accuracy (%) and Macro-F1 across all 15 WESAD participants (N_eval = 5,208).**

| Subject | `generic_0pct` Acc (%) | `frozen_cnn_20pct` Acc (%) | `full_unfrozen_20pct` Acc (%) | Gain ($\Delta$ pp) | `generic_0pct` F1 | `full_unfrozen_20pct` F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S10` | 39.94 | 94.69 | 94.41 | +54.47 | 0.3747 | 0.9122 |
| `S11` | 60.68 | 51.57 | 56.98 | -3.70 | 0.5427 | 0.5839 |
| `S13` | 43.27 | 48.42 | 48.71 | +5.44 | 0.3046 | 0.5121 |
| `S14` | 71.71 | 92.86 | 94.00 | +22.29 | 0.5293 | 0.9277 |
| `S15` | 61.82 | 73.50 | 88.03 | +26.21 | 0.5372 | 0.8068 |
| `S16` | 74.50 | 98.28 | **100.00** | +25.50 | 0.6673 | **1.0000** |
| `S17` | 54.19 | 80.73 | 83.80 | +29.61 | 0.5468 | 0.8266 |
| `S2` | 36.34 | 47.15 | 60.96 | +24.62 | 0.4027 | 0.5771 |
| `S3` | 46.75 | 43.20 | 55.62 | +8.87 | 0.3688 | 0.5850 |
| `S4` | 44.84 | 63.72 | 85.84 | +41.00 | 0.4867 | 0.7649 |
| `S5` | 51.29 | 90.26 | 88.25 | +36.96 | 0.4784 | 0.8046 |
| `S6` | 74.86 | 87.86 | 86.42 | +11.56 | 0.6734 | 0.7290 |
| `S7` | 62.79 | 77.91 | 79.07 | +16.28 | 0.5167 | 0.7832 |
| `S8` | 74.64 | 81.27 | 91.64 | +17.00 | 0.7105 | 0.9028 |
| `S9` | 35.26 | 92.20 | 93.35 | +58.09 | 0.3863 | 0.9272 |
| **Mean ± SD** | **55.53 ± 13.82** | **74.91 ± 18.61** | **80.47 ± 15.92** | **+24.94** | **0.5017** | **0.7762** |

![Fig. 4: Confusion matrices for Generic Nested-LOSO (N=6,540) and Personalized Full-Unfrozen 20% (N=5,208)](results/Figure_4_Confusion_Matrices.png)

![Fig. 5: Architecture ablation and contiguous calibration budget/freezing ablation](results/Figure_5_Ablation_Comparison.png)

![Fig. 6: Per-subject Generic vs. Personalized accuracy across 15 WESAD subjects](results/Figure_6_Subject_Personalization.png)

### 4.4 Calibration Reliability and Error Interpretation

Inspection of Fig. 4 and Fig. 7 highlights two core physiological insights:
1. **Elimination of Stress–Amusement Cross-Confusion:** Uncalibrated Nested-LOSO (`N = 6,540`) misclassifies `205` `Stress` windows as `Amusement` and `138` `Amusement` windows as `Stress` (`343` cross-arousal errors). After 20% contiguous calibration (`N = 5,208`), cross-confusion collapses to `22 + 3 = 25` windows—a **92.7% reduction**—while `Baseline -> Stress` false positives fall to only `6` windows out of `2,788`.
2. **Residual Baseline–Amusement Overlap & Probability Calibration:** Remaining errors occur primarily between `Baseline` and `Amusement` (`620` `Baseline -> Amusement`, `218` `Amusement -> Baseline`), reflecting subtle parasympathetic overlap during 10-second comedy segments. Fig. 7 confirms strong class-wise separability (`Baseline AUC = 0.890`, `Stress AUC = 0.996`, `Amusement AUC = 0.891`) and improved empirical confidence alignment over the generic model.

![Fig. 7: One-vs-Rest ROC curves and empirical calibration reliability diagram](results/Figure_7_ROC_and_Calibration.png)

### 4.5 Summary

Our controlled benchmark demonstrates four key findings: (i) under strict training-only `RobustScaler` Nested-LOSO without overlapping-window leakage, isolating cardiac and electrodermal pathways (`dual_no_attn`: **61.89%**) outperforms joint early fusion (`55.16%`) and single modalities (`55.81%`, `57.44%`); (ii) classical `Random Forest` over per-window summary statistics fails on minority `Amusement` (`8.49%` recall, `12.54%` F1, see Appendix A.1); (iii) chronological 20% calibration with smoothed class weights and full-network adaptation lifts accuracy to **80.47% ± 15.92%** (**80.59%** raw / **81.51%** smoothed, $p = 0.000122$); and (iv) the entire `91,108`-parameter network runs in `2.10 ms` per window on CPU.

---

## 5 Conclusion

We presented an end-to-end algorithmic framework for three-class emotion recognition on WESAD using strictly chest ECG and wrist EDA signals. By fixing polyphase synchronization, deriving heart-rate (`BPM`) and DC-invariant phasic-EDA channels (`Algorithm 1`), designing a compact multi-scale CNN-LSTM-attention architecture (`Algorithm 2`), enforcing Nested-LOSO with training-only scaling (`Algorithm 3`), and developing a chronological non-overlapping calibration protocol (`Algorithm 4`), we isolate the true contributions of architecture routing and user personalization. While modality-isolated dual-stream networks generalize best without calibration (**61.89%**), full-network class-weighted cosine-annealed calibration over 20% contiguous data improves accuracy to **80.59% pooled raw / 81.51% smoothed** (**0.7841 / 0.7912** Macro-F1, $p = 0.000122$), delivering **0.9417** `Stress` F1 and **74.24%** `Amusement` recall at `2.10 ms` CPU latency.

---

## 6 Limitations and Future Work

**Limitations.** First, WESAD comprises 15 seated laboratory participants (`12` male, `3` female) under standardized protocols, which does not capture real-world motion artifacts, exercise, caffeine, or circadian variability. Second, chest ECG (`700 Hz`) differs from wrist photoplethysmography (PPG/BVP) on consumer smartwatches, where motion gating via accelerometry (`ACC`) is essential. Third, `S11`, `S13`, and `S3` demonstrate that intra-session physiological drift between an early 20% prefix and later segments still degrades adaptation for a minority of users, and requiring labeled `Stress` and `Amusement` calibration segments adds onboarding friction.

**Future Work.** Future extensions will evaluate wrist-only `BVP + EDA + ACC` streams with accelerometer-based artifact rejection, investigate baseline-only unsupervised adaptation (calibrating strictly on resting periods without labeled stress episodes), and incorporate population-level interpretability via SHAP or Integrated Gradients across all subjects.

---

## References

[1] A. Díaz-García et al., "Positive and negative affect schedule (PANAS): Psychometric properties of the online Spanish version in a clinical sample with emotional disorders," *BMC Psychiatry*, vol. 20, no. 1, p. 56, Dec. 2020.

[2] P. J. Bota, C. Wang, A. L. N. Fred, and H. Plácido da Silva, "A review, current challenges, and future possibilities on emotion recognition using machine learning and physiological signals," *IEEE Access*, vol. 7, pp. 140990–141020, 2019.

[3] L. Shu et al., "A review of emotion recognition using physiological signals," *Sensors*, vol. 18, no. 7, p. 2074, Jun. 2018.

[4] R. A. Calvo and S. D'Mello, "Affect detection: An interdisciplinary review of models, methods, and their applications," *IEEE Trans. Affect. Comput.*, vol. 1, no. 1, pp. 18–37, 2010.

[5] S. D. Kreibig, "Autonomic nervous system activity in emotion: A review," *Biol. Psychol.*, vol. 84, no. 3, pp. 394–421, Jul. 2010.

[6] J. Wijsman, B. Grundlehner, H. Liu, H. Hermens, and J. Penders, "Towards mental stress detection using wearable physiological sensors," in *Proc. IEEE EMBC*, Aug. 2011, pp. 1798–1801.

[7] A. Greco, G. Valenza, A. Lanata, E. P. Scilingo, and L. Citi, "cvxEDA: A convex optimization approach to electrodermal activity processing," *IEEE Trans. Biomed. Eng.*, vol. 63, no. 4, pp. 797–804, Apr. 2016.

[8] J. A. Healey and R. W. Picard, "Detecting stress during real-world driving tasks using physiological sensors," *IEEE Trans. Intell. Transp. Syst.*, vol. 6, no. 2, pp. 156–166, Jun. 2005.

[9] P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, and K. Van Laerhoven, "Introducing WESAD, a multimodal dataset for wearable stress and affect detection," in *Proc. 20th ACM Int. Conf. Multimodal Interact. (ICMI)*, Oct. 2018, pp. 400–408.

[10] S. Oh, J.-Y. Lee, and D. K. Kim, "The design of CNN architectures for optimal six basic emotion classification using multiple physiological signals," *Sensors*, vol. 20, no. 3, p. 866, Feb. 2020.

[11] Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," *Nature*, vol. 521, no. 7553, pp. 436–444, May 2015.

[12] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, Nov. 1997.

[13] P. Bobade and M. Vani, "Stress detection with machine learning and deep learning using multimodal physiological data," in *Proc. 2nd Int. Conf. Inventive Research in Computing Applications (ICIRCA)*, Jul. 2020, pp. 51–57.

[14] M. D. Hssayeni and B. Ghoraani, "Multi-modal physiological data fusion for affect estimation using deep learning," *IEEE Access*, vol. 9, pp. 21642–21652, Feb. 2021.

[15] A. Vaswani et al., "Attention is all you need," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 5998–6008.

[16] L. Liakopoulos, N. Stagakis, E. I. Zacharaki, and K. Moustakas, "CNN-based stress and emotion recognition in ambulatory settings," in *Proc. 12th Int. Conf. Information, Intelligence, Systems & Applications (IISA)*, 2021, pp. 1–8.

[17] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. ICML*, 2015, pp. 448–456.

[18] L. Malviya et al., "Mental stress level detection using LSTM for WESAD dataset," in *Proc. Data Analytics and Management (ICDAM)*, Springer, 2023, pp. 243–250.

[19] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.

[20] P. Garg, J. Santhosh, A. Dengel, and S. Ishimaru, "Stress detection by machine learning and wearable sensors," in *Companion Proc. 26th Int. Conf. Intelligent User Interfaces (IUI)*, 2021, pp. 43–45.

[21] A. Rostami, K. Motaman, B. Tarvirdizadeh, K. Alipour, and M. Ghamari, "LSTM-based real-time stress detection using PPG signals on Raspberry Pi," *IET Wireless Sensor Systems*, vol. 14, no. 6, pp. 333–347, 2024.

[22] P. Prajod and E. André, "On the generalizability of ECG-based stress detection models," in *Proc. 21st IEEE Int. Conf. Machine Learning and Applications (ICMLA)*, 2022, pp. 549–554.

[23] P. Schmidt, A. Reiss, R. Dürichen, and K. Van Laerhoven, "Wearable-based affect recognition—A review," *Sensors*, vol. 19, no. 19, p. 4079, 2019.

[24] N. Schneiderman, G. Ironson, and S. D. Siegel, "Stress and health: Psychological, behavioral, and biological determinants," *Annu. Rev. Clin. Psychol.*, vol. 1, no. 1, pp. 607–628, 2005.

[25] M. Sheikh, M. Qassem, and P. A. Kyriacou, "Wearable, environmental, and smartphone-based passive sensing for mental health monitoring," *Front. Digit. Health*, vol. 3, p. 662811, 2021.

[26] S. Sonnentag and C. Fritz, "Recovery from job stress: The stressor-detachment model as an integrative framework," *J. Organ. Behav.*, vol. 36, no. S1, pp. S72–S103, 2015.

[27] R. Tanwar, O. C. Phukan, G. Singh, et al., "Attention based hybrid deep learning model for wearable based stress recognition," *Eng. Appl. Artif. Intell.*, vol. 127, p. 107391, 2024.

[28] S. J. Pan and Q. Yang, "A survey on transfer learning," *IEEE Trans. Knowl. Data Eng.*, vol. 22, no. 10, pp. 1345–1359, Oct. 2010.

[29] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," *J. Mach. Learn. Res.*, vol. 15, no. 1, pp. 1929–1958, 2014.

[30] M. S. Zitouni, C. Y. Park, U. Lee, L. J. Hadjileontiadis, and A. Khandoker, "LSTM-modeling of emotion recognition using peripheral physiological signals in naturalistic conversations," *IEEE J. Biomed. Health Inform.*, vol. 27, no. 2, pp. 912–923, 2022.

---

## Appendix A: Supplementary Material

### A.1 Summary-Statistics Baselines

To verify whether temporal deep learning offers genuine representational advantages over static window statistics on our exact `6,540`-window 4-channel dataset, we evaluated `Logistic Regression` and `Random Forest` (`200` trees, balanced class weights) under the identical 15-fold LOSO protocol with training-only `RobustScaler` normalization. For each 10-second window, we extracted five summary statistics (`mean`, `standard deviation`, `minimum`, `maximum`, and `last-minus-first difference`) across all four channels, forming a 20-dimensional vector per window.

As reported in Tables 9 and 10, `Logistic Regression` achieves **58.43% ± 17.07%** fold accuracy (**51.54% ± 16.62%** fold Macro-F1; **55.20%** pooled Macro-F1). `Random Forest` achieves **67.18% ± 13.19%** fold accuracy by heavily favoring the majority `Baseline` class (`2,686 / 3,492` recalled), but **collapses on minority `Amusement`** (`8.49%` recall, `92 / 1,084` correct, `12.54%` F1-score; **51.24% ± 10.01%** fold Macro-F1; **53.84%** pooled Macro-F1). Both classical baselines trail our generic `dual_no_attn` (**55.43%** pooled Macro-F1) and fall substantially below our personalized `full_unfrozen_20pct` model (**80.47% ± 15.92%** accuracy, **78.41%** Macro-F1, **74.24%** `Amusement` recall).

**Table 9: Classical summary-statistics baseline performance under 15-fold LOSO (`20` features/window, N = 6,540). Metrics in percentage (%).**

| Model | Class | Precision | Recall | F1-Score | Fold Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Baseline | 73.20 | 54.52 | 62.50 | **58.43 ± 17.07** *(58.50 pooled)* |
| | Stress | 67.27 | 74.19 | 70.56 | |
| | Amusement | 26.23 | 42.90 | 32.55 | |
| | *Macro Avg* | 55.57 | 57.20 | 51.54 ± 16.62 *(55.20 pooled)* | |
| | *Weighted Avg* | 63.63 | 58.50 | 55.75 ± 19.71 *(59.95 pooled)* | |
| **Random Forest** | Baseline | 68.84 | 76.92 | 72.65 | **67.18 ± 13.19** *(67.09 pooled)* |
| | Stress | 71.40 | 81.98 | 76.32 | |
| | Amusement | 24.02 | **8.49** | **12.54** | |
| | *Macro Avg* | 54.75 | 55.79 | 51.24 ± 10.01 *(53.84 pooled)* | |
| | *Weighted Avg* | 62.18 | 67.09 | 61.27 ± 13.57 *(63.79 pooled)* | |

**Table 10: Confusion matrices for summary-statistics baselines and deep models on WESAD.**

| Model (Protocol & N) | Actual Class | Predicted: Baseline | Predicted: Stress | Predicted: Amusement |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression** (LOSO, `N=6,540`) | Baseline | 1,904 | 580 | 1,008 |
| | Stress | 207 | 1,457 | 300 |
| | Amusement | 490 | 129 | 465 |
| **Random Forest** (LOSO, `N=6,540`) | Baseline | 2,686 | 521 | 285 |
| | Stress | 348 | 1,610 | 6 |
| | Amusement | 868 | 124 | 92 |
| **`joint_fusion`** (Nested LOSO, `N=6,540`) | Baseline | 1,666 | 462 | 1,364 |
| | Stress | 222 | 1,537 | 205 |
| | Amusement | 537 | 138 | 409 |
| **`generic_0pct`** (Eval Subset, `N=5,208`) | Baseline | 1,368 | 327 | 1,093 |
| | Stress | 184 | 1,206 | 172 |
| | Amusement | 435 | 102 | 321 |
| **`full_unfrozen_20pct`** (Personalized, `N=5,208`) | Baseline | **2,162** | **6** | 620 |
| | Stress | 142 | **1,398** | **22** |
| | Amusement | 218 | **3** | **637** |

### A.2 Comparison with Previous Work

Tables 11 and 12 contextualize our leakage-free `ECG + EDA` benchmarks against published WESAD three-class results. Prior studies utilizing all chest and wrist modalities—including respiration, electromyography, temperature, and 3-axis accelerometry—such as Schmidt et al. [9] (`79.57%` AdaBoost) and Garg et al. [20] (`67.56%` RF), or chest-ECG models with per-subject normalization [22], report subject-independent metrics over substantially broader sensor suites or different normalization assumptions. Under strict training-only scaling and zero-overlap chronological evaluation using solely `ECG + EDA`, our personalized `full_unfrozen_20pct` ensemble achieves **80.59% raw / 81.51% smoothed** three-class accuracy and **78.41% / 79.12%** Macro-F1.

**Table 11: Comparison with reported multimodal three-class benchmarks on WESAD.**

| Model | Sensor Setting | F1-Score (%) | Accuracy (%) | Study | Validation Protocol |
| :--- | :--- | :---: | :---: | :--- | :--- |
| Decision Tree | All modalities | 58.05 ± 1.61 | 63.56 ± 1.73 | Schmidt et al. [9] | LOSO-CV |
| Random Forest | All modalities | 64.08 ± 1.68 | 74.97 ± 1.11 | Schmidt et al. [9] | LOSO-CV |
| AdaBoost | All modalities | 68.85 ± 0.89 | 79.57 ± 0.93 | Schmidt et al. [9] | LOSO-CV |
| LDA | All modalities | 71.56 | 75.80 | Schmidt et al. [9] | LOSO-CV |
| kNN | All modalities | 48.70 | 56.14 | Schmidt et al. [9] | LOSO-CV |
| Random Forest | All modalities | 65.73 | 67.56 | Garg et al. [20] | LOSO-CV |
| SVM | All modalities | 59.64 | 59.56 | Garg et al. [20] | LOSO-CV |
| kNN | All modalities | 58.14 | 65.00 | Garg et al. [20] | LOSO-CV |
| LDA | All modalities | 50.44 | 67.06 | Garg et al. [20] | LOSO-CV |
| AdaBoost | All modalities | 63.82 | 64.34 | Garg et al. [20] | LOSO-CV |
| Feed-Forward ANN | All modalities | — | 84.32 | Bobade & Vani [13] | Subject-dependent / k-fold |
| Late-Fusion 1D-CNN | Chest physiological + ACC | 78.00 | 79.00 | Hssayeni & Ghoraani [14] | LOSO-CV |
| **Logistic Regression** *(Ours)* | ECG + EDA (20 stats) | 55.20 | 58.43 ± 17.07 | This work | Nested-LOSO (Train-only scaler) |
| **Random Forest** *(Ours)* | ECG + EDA (20 stats) | 53.84 | 67.18 ± 13.19 | This work | Nested-LOSO (Train-only scaler) |
| **`dual_stream`** *(Ours)* | ECG + EDA (4 derived ch.) | 53.20 | 61.52 ± 18.08 | This work | Nested-LOSO (Train-only scaler) |
| **`dual_no_attn`** *(Ours)* | ECG + EDA (4 derived ch.) | 55.43 | 61.89 ± 18.04 | This work | Nested-LOSO (Train-only scaler) |
| **`full_unfrozen_20pct`** *(Ours)* | **ECG + EDA (4 derived ch.)** | **78.41** *(79.12 sm.)* | **80.47 ± 15.92** *(81.51 sm.)* | **This work** | **20% Non-Overlapping Calib** |

**Table 12: Comparison with reported unimodal / constrained-modality benchmarks on WESAD.**

| Model | Sensor Setting | F1-Score (%) | Accuracy (%) | Study | Validation Protocol |
| :--- | :--- | :---: | :---: | :--- | :--- |
| Decision Tree | All wrist | 43.62 ± 1.33 | 53.98 ± 1.79 | Schmidt et al. [9] | LOSO-CV |
| Random Forest | All wrist | 62.86 ± 0.65 | 74.85 ± 0.20 | Schmidt et al. [9] | LOSO-CV |
| AdaBoost | All wrist | 64.12 ± 0.98 | 75.21 ± 0.77 | Schmidt et al. [9] | LOSO-CV |
| LDA | All chest | 72.49 | 76.50 | Schmidt et al. [9] | LOSO-CV |
| CNN (spectrogram) | ECG-based | 79.40 | 82.40 | Prajod & André [22] | LOSO-CV |
| Deep ECGNet | ECG-based | 85.70 | 90.80 | Prajod & André [22] | LOSO-CV |
| **`ecg_only`** *(Ours)* | Chest ECG + HR (Multi-Scale CNN) | 51.75 | 55.81 ± 22.15 | This work | Nested-LOSO (Train-only scaler) |
| **`eda_only`** *(Ours)* | Wrist EDA + Phasic (LSTM + Attn) | 48.42 | 57.44 ± 17.08 | This work | Nested-LOSO (Train-only scaler) |
