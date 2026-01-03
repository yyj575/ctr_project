CTR项目：从LR到FM的演进细节
1. 为什么从LR转向FM？ 

核心公式与二阶交叉LR (线性关系)：LR 本质上是所有特征的加权求和：$$y = w_0 + \sum_{i=1}^{n} w_i x_i$$它假设特征之间是独立的。如果想让 LR 学习“男性”和“球鞋”之间的关联，必须人工手动组合特征（Feature Crossing），这在特征量级达到千万级时几乎不可能实现。FM (特征交叉)：FM 在 LR 的基础上增加了二阶交叉项：$$y = w_0 + \sum_{i=1}^{n} w_i x_i + \sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle v_i, v_j \rangle x_i x_j$$它能够自动捕捉特征两两之间的相互作用。

•LR局限性：只能处理一阶线性关系，必须手动进行特征交叉（Feature Cross），在稀疏数据下极度依赖人工经验。

• FM优势：自动进行二阶特征交叉。通过**隐向量（Embedding）**内积表示交叉权重，解决了在高度稀疏数据下，两个特征从未同时出现导致权重无法训练的问题。

2. FM 核心数学优化 (和的平方 - 平方的和)

为了将二阶交叉的复杂度从 $O(n^2)$ 降低到 $O(kn)$，利用了类似方差计算的技巧： 
由于 FM 的二阶项涉及两两组合，直接计算是 $O(n^2)$。在实现时，大家都会用这个公式进行优化，你可以直接记下来，这在手写 FM 时是必用的：$$\sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle v_i, v_j \rangle x_i x_j = \frac{1}{2} \sum_{f=1}^{k} \left( \left( \sum_{i=1}^{n} v_{i,f} x_i \right)^2 - \sum_{i=1}^{n} v_{i,f}^2 x_i^2 \right)$$这个优化把复杂度降到了 $O(kn)$，这就是为什么 FM 能跑得和 LR 一样快的原因。
• 工程实现：在PyTorch中利用矩阵运算并行化计算。

线性层 (nn.Linear) 的做法： 计算 $\mathbf{x} \cdot \mathbf{W}$。 
嵌入层 (nn.Embedding) 的做法： 直接调用 Embedding.lookup(3)，从内存里把第 3 行的数据拿出来。
3. 数据处理关键点

• 数值特征 (I1-I13)：使用 `log1p` 处理长尾分布，并做 `StandardScaler`。注意处理负值（截断为0或填补中位数），防止 `log` 计算出现 `-inf`。

• 类别特征 (C1-C26)：使用 `FeatureHasher` 或 `Embedding` 处理。工业界倾向于将数值特征也进行**分桶（Bucketization）**离散化。

4. 训练细节

• 损失函数：二分类使用 `BCELoss` (配合输出层Sigmoid) 或 `BCEWithLogitsLoss`。

• 优化器：推荐使用 `Adam`，其自适应学习率更适合处理稀疏梯度。

• 过拟合控制：加入L2正则化 (`weight_decay`) 和 Early Stopping。
