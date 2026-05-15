# BEV感知算法及其发展脉络
BEV全称为Bird’s eye view（鸟瞰视角），BEV感知是将摄像头或雷达采集的视觉信息转换至鸟瞰视角进行相关感知的任务。

在传统的image-view方案中，3D目标检测、障碍物实例分割、车道线分割、轨迹预测等各项感知任务互相分离，使得该方案下的自动驾驶算法
需要串联多个子模块，极大增加了算法的开发、维护成本。而BEV感知在BEV视角下统一完成多任务，能够让这些感知任务在一个算法框架下实
现。

## transformer

### Attention

#### 数学表示
设输入序列为 $X \in \mathbb{R}^{n \times d}$，其中 $n$ 是序列长度，$d$ 是特征维度。

1. 首先通过线性变换得到 $Q$、$K$、$V$：

$$
Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V
$$

其中：

- $W_Q, W_K, W_V \in \mathbb{R}^{d \times d_k}$
- $d_k$ 是每个头的维度，通常 $d_k = d / h$，$h$ 是头数

2. 注意力权重计算（Scaled Dot-Product Attention）：

$$
\operatorname{Attention}(Q, K, V)
= \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

解释：

- $QK^\top \in \mathbb{R}^{n \times n}$：每个 Query 与每个 Key 的相似度
- 除以 $\sqrt{d_k}$：缩放，避免向量维度过大导致 softmax 梯度消失
- $\operatorname{softmax}$：得到每个 token 对其他 token 的注意力权重
- 最后乘 $V$：得到加权信息
***

#### 多头注意力

单个头可能不足以捕捉多种关系，所以引入多头机制：

$$
\operatorname{MultiHead}(Q, K, V)
= \operatorname{Concat}(\operatorname{head}_1, \ldots, \operatorname{head}_h)W_O
$$

每个头：

$$
\operatorname{head}_i
= \operatorname{Attention}(QW_Q^i, KW_K^i, VW_V^i)
$$

- 可以让模型同时关注不同的关系模式，例如语法、语义、局部/全局关系
- 最后通过 $W_O$ 线性映射回原始维度

具体实现上：
1. 多头注意力首先对输入特征做线性映射，得到查询、键和值：

$$
Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V
$$

其中输入维度为

$$
E = num_{\text{head}} \times dim_{\text{head}}
$$

通常有：

$$
W_Q, W_K, W_V \in \mathbb{R}^{E \times E}
$$

- 实际实现中，Self-Attention也常将三个线性层合并为一个大的全连接层：

$$
W_{QKV} \in \mathbb{R}^{E \times 3E}
$$

一次性得到：

$$
[Q, K, V] = XW_{QKV}
$$

- Cross-Attention的Query 来自 Decoder，Key 和 Value 来自 Encoder。实际实现中通常会写成：
$$
Q = X_{\text{query}}W_Q
[K, V] = X_{\text{context}}W_{KV}

\text{其中：}

W_Q \in \mathbb{R}^{E_q \times E}
W_{KV} \in \mathbb{R}^{E_c \times 2E}

\text{一次性得到：}

[K, V] = X_{\text{context}}W_{KV}

\text{然后计算：}

\text{CrossAttention}(Q, K, V) = \text{softmax}\left( \frac{QK^\top}{\sqrt{d_k}} \right) V
$$

2. 得到 $Q$、$K$、$V$ 后，再将它们按照头数拆分：

$$
Q, K, V \in \mathbb{R}^{n \times E}
\rightarrow
\mathbb{R}^{num_{\text{head}} \times n \times dim_{\text{head}}}
$$

于是第 $i$ 个头拥有自己的查询、键和值：

$$
Q_i, K_i, V_i \in \mathbb{R}^{n \times dim_{\text{head}}}
$$

每个头独立执行 Scaled Dot-Product Attention：

$$
\operatorname{head}_i
=
\operatorname{Attention}(Q_i, K_i, V_i)
=
\operatorname{softmax}
\left(
\frac{Q_iK_i^\top}{\sqrt{dim_{\text{head}}}}
\right)V_i
$$

由于不同头对应不同的投影子空间，因此不同头可以关注不同类型的关系，例如局部关系、全局关系、语义相似性或结构关系。

3. 多个头的输出经过concat拼接为$num_{\text{head}} \times dim_{\text{head}}$

***

#### encoder结构
标准 Transformer Encoder 由多个相同的 Encoder Layer 堆叠而成。
每Encoder Layer包含两个核心模块：
- Multi-Head Self-Attention
- Feed Forward Network：两层全连接，通常先升维4倍，然后再降维4倍恢复

#### decoder结构
Decoder 也由多个 Decoder Layer 堆叠而成，每层包括：
- Masked Multi-Head Self-Attention
- Cross-Attention
- Feed Forward Network

#### token embedding和position embedding

***

### ViT

### SwinTransformer


## 特征空间转换

### LSS
自底向上方法比较早的代表工作是LSS，后来BEVDet、BEVDepth等也是基于LSS的框架来进行优化。
基本流程：
- 相机图像深度估计，得到包含图像特征（和深度分布概率）的锥视（点云）
- 结合相机内外参把所有相机的视锥（点云）分配到BEV网格中，对每个栅格中的多个视锥点进行sum-pooling计算，形成BEV特征图
  - 通过相机内参 K将像素坐标映射到相机坐标系下的射线 $r=K^{−1}\begin{bmatrix}x_1 \\x_2 \\x_3 \end{bmatrix}​​$
  - 通过相机外参将像素点转到世界坐标系 $X_{world}​=R⋅(r⋅d)+t$

#### BEVDepth
基于LSS，自底向上的BEV方法，非常依像素赖深度估计，优化深度估计质量是提升多视角3D目标检测的关键。
![BEVDepth Overall Architecture](BEVDepth\flow_chart.png)
关键设计包括：
- **BEVDepth直接用 LiDAR 提供的真实深度监督深度预测**
- 引入**相机信息感知模块**，不仅在 View Transformer 里用 K / T 做几何投影，还把相机参数引入到 DepthNet 内部
  - 构造了一个 27 维 camera-aware 向量
    - 从相机内参K中取 4 维$\begin{bmatrix}f_x & f_y & c_x & c_y \end{bmatrix}$
    - 从图像增强矩阵IDA中取6维，也就是二维仿射变换相关参数$\begin{bmatrix}ida_{00} & ida_{01} & ida_{02} & ida_{10} & ida_{11} & ida_{12} \end{bmatrix}$
    - 从BEV 增强矩阵BDA中取 5 维$\begin{bmatrix}bda_{00} & bda_{01} & bda_{10} & bda_{11} & bda_{22} \end{bmatrix}$
    - 从外参矩阵中T中取12维
  - MLP就是两层全连接，输出$\begin{bmatrix}B*N & 512 & 1 & 1 \end{bmatrix}$
  - 通过SE模块作用到图像特征$\begin{bmatrix}B*N & 512 & H & W \end{bmatrix}$
  ![Depth Prediction](BEVDepth\depth_prediction.png)
- 引入**深度细化模块**, 在 image feature 已经按深度概率 lift 成 3D frustum feature 之后，对这个 frustum feature 沿着 depth 维度做局部卷积修正，让被错误深度放错位置的特征有机会被“搬回”更合理的位置



### BEVFormer
自顶向下方法的典型代表是Tesla用Transformer构建BEV，2020年10月发布的FSD Beta软件视觉感知模块已开始应用此方法，在2021年Tesla AI-Day上Andrej Karparthy披露了更多技术思想。上海AILab团队做了类似的技术实现，并以BEVFormer公布了相关工作。
基本流程：
- 先预定义待生成的BEV特征图
- 利用Transformer全局感知能力在多个视角图像的特征中多次查询相应信息，并把信息融合更新到BEV特征图中
![BEVFormer Overall Architecture](BEVFormer\overall_architecture.png)

论文中强调它使用 spatial cross-attention 聚合多相机空间信息，使用 temporal self-attention 融合历史 BEV 信息。
**spatial cross-attention**: 最关键部分
- 根据相机的内参、外参，计算每个BEV网格在不同相机图像上的对应区域
- 用 cross-attention 从图像特征中取信息
temporal self-attention: 能改善速度估计和低可见度目标召回
- 历史 BEV 特征通过自车运动补偿后，和当前 BEV 进行 temporal self-attention 融合

**temporal self-attention**: 

### Transfusion


### BEVFusion


