# FastMAGI2

MAGI-2 NVFP4 的独立 C++17 / CUDA 推理引擎，当前为开发版。支持单卡、四卡张量并行、多卡专家并行和 CPU/GPU 混合推理。可生成带音轨的文生视频和首帧图生视频，输出 H.264 + 44.1 kHz 双声道 AAC 的 MP4。推理、构建和服务都无需 Python、Torch、Diffusers 或正在运行的 FastLLM 实例。

## 许可与模型使用

本仓库自行编写的引擎代码按 [Apache-2.0](LICENSE) 提供。模型权重单独获取。Sand AI 的 MAGI 材料及其适用范围内的衍生模型和输出受 [MAGI 模型社区许可协议](third_party/magi/LICENSE) 约束。分发前请阅读第 IV 节，商业使用须事先取得书面许可。第三方声明见 [NOTICE](NOTICE)。

## 构建

Linux、CMake 3.24+、C++17、CUDA Toolkit 12、cuBLAS、OpenSSL 开发头文件和 libcrypto、支持 libx264 和 AAC 的 FFmpeg。建议在本地高速盘放权重。BF16 路径要求 SM80 及以上。已使用 CUDA 12.9 构建同时包含 SM80、SM86、SM89、SM120 的发布版本。

```sh
cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j 6
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/install"
```

按目标 GPU 修改 `CMAKE_CUDA_ARCHITECTURES`。参数和负载分配测试可单独运行 `ctest --test-dir build -R options`，内核测试需要 GPU。部署时可加 `-DBUILD_TESTING=OFF`，此时不构建测试程序，也不编入内核自测代码。

## 权重

使用 [mesmertech/MAGI-2-NVFP4](https://huggingface.co/mesmertech/MAGI-2-NVFP4) 的 41 个分片。模型目录均相对于 `--model`。下载工具只依赖 Python 标准库和 curl，可设置 `HF_ENDPOINT`。已有权重可直接使用。清单固定了源仓库版本和哈希。

```sh
export MODEL=/data/models/MAGI-2-NVFP4
python3 tools/download.py "$MODEL"
build/check-magi "$MODEL"
```

| 子目录 | 组件 | 文件总量，十进制 GB |
| --- | --- | ---: |
| base | MAGI-2 NVFP4、索引与音频统计量 | 272.25 |
| text_encoder | Qwen3.5-27B BF16 | 55.59 |
| vae | Wan2.2_VAE.pth，首帧编码 | 2.82 |
| turbo_vae | MAGI-2-TurboVAED，视频解码 | 0.43 |
| ear_vae | EAR_VAE，音频解码 | 0.59 |

一份模型共 331,672,492,439 字节，约 309 GiB。下载工具会自动校验文件。已有模型可以用 `python3 tools/download.py "$MODEL" --verify-only` 单独校验。两个 VAE 存档通过固定 SHA-256 和数据偏移读取，运行时不执行 pickle。

需要高速盘副本时，可以在下载命令后追加 `--copy-to /path/to/cache/MAGI-2-NVFP4`，再将 `MODEL` 指向该目录。副本需要额外 309 GiB。云实例应选择已排除在系统检查点之外的高速盘路径，重启后若临时缓存丢失可改用持久盘原件。

## 生成

```sh
build/fastmagi2-generate --model "$MODEL" \
    --prompt 'A red paper sailboat bobs on a blue lake. Quiet lapping water.' \
    --width 512 --height 288 --fps 12.5 --seconds 1.6 --steps 16 --seed 42 --output lake.mp4
```

加 `--image first.png` 使用首帧条件，采样全程保持第一帧潜变量及其零时间条件。默认 896×512、12.5 fps、5 秒、16 步。宽高须为 16 的整数倍，fps 可选 12.5 或 25。时长向上对齐到 VAE 可输出的帧数，25 fps 最后一帧复制一次。程序拒绝覆盖已有输出。

### 实验性视频块稀疏注意力

命令行和 HTTP 服务启动时均可加 `--video-keep N`，取值为 1 到 100 的整数，默认 100，执行原始全局注意力。需要保留同种子的构图和动作时请使用默认值。长视频可先试 50，追求速度可试 20。越低的预算通常带来越大的画面变化。

```sh
build/fastmagi2-generate --model "$MODEL" --seed 42 \
    --prompt 'A skier carves smooth turns down a sunlit snowy slope.' \
    --width 1280 --height 720 --seconds 10 --fps 25 --steps 16 \
    --cpu-heads auto --video-keep 20 --output preview.mp4
```

- N 指每个查询头保留的完整视频 KV 块百分比，向上取整。程序按时间、行、列顺序每 128 个视频 token 分一块。相邻帧与当前帧的局部邻域、图生视频的首帧条件优先保留，预算过小时自动提高。音频、文本及末尾不足一块的视频在查询和 KV 两侧均保留完整连接。
- 每层按旋转位置编码后的 Q、K 块均值打分。每个查询块、每个头独立决定高分块和抽样块的比例。分数集中时优先保留高分块，分布平坦时多从其余排名区间等距取样。每个样本按代表的块数修正 softmax 权重。仅设置 `--video-keep` 时保留 NVFP4 权重、BF16 输入与 FP32 累加，注意力结果是近似值。后续层的音频、文本也可能随视频变化。
- 单卡、多卡和 CPU 混推共用此选项。超过 2,048 个完整视频块时，按查询页分批对全部候选页排序，复用临时显存。只有预算或局部保护覆盖全部块时才使用全局注意力。运行日志显示实际保留块数。短片中注意力占比较低，提速可能很小。
- 720P、25 fps、30 秒共 5,287 个完整视频块，`--video-keep 20` 每个查询头保留 1,058 块。HTTP 服务启动时显式选择稀疏模式后，视频 token 预算从 240,000 提高到 676,800，足够接受上述规格。模型、激活和通信缓冲区仍需足够的显存，建议用四卡 TP4。命令行与 HTTP 都限制时长不超过 30 秒。

### 可选的 SageAttention 2 量化计算

在上面的命令中加 `--sage-attention`，同时指定 `--video-keep 1..99`。命令行和 HTTP 服务启动参数相同。需要使用 SM89 或更新架构的 GPU，并为该架构编译。稀疏计算不支持此后端时会报错。默认关闭，未启用稀疏时仍使用 BF16 全局注意力。

这是为 MAGI-2 分组查询和稀疏页表编写的 CUDA 实现，参考 [SageAttention 2](https://github.com/thu-ml/SageAttention) 的量化方法，无需安装 Python 包。保留原有选块和采样补偿，完整视频块的查询用 INT8 计算 QK，FP8 E4M3 计算 PV，FP32 维护 softmax 和分块累加结果。音频、文本和视频尾部作为查询时走原有全局 BF16 路径。权重格式与精度不变，激活量化会引入额外误差，可能改变画面和音频。

## 专家放置

命令行生成和 HTTP 服务支持以下启动参数。默认单卡，所有专家在 GPU 上执行。

| 选项 | 作用 |
| --- | --- |
| `--cpu-heads auto` | 常规模式下按首个 MoE 层实测成本分配专家。流式读取时自动选 0 个 CPU 专家头 |
| `--stream-weights` | 强制启用小内存路径，按可用主存自动配置专家缓存 |
| `--ssd-cache auto\|GiB` | 默认自动。非负整数会启用流式读取并限制专家主存缓存，0 关闭主存缓存。多卡共用总预算 |
| `--cpu-heads 4 --cpu-threads 120` | 最后 4 个专家头在 CPU 上计算，前 12 个在 GPU 上并行计算 |
| `--cpu-heads 16 --cpu-threads 120` | 全部路由专家由 CPU 计算，释放显存。主干、共享专家和路由仍由 GPU 计算 |
| `--expert-gpus 2` | 从 `--device` 指定的可见设备起，连续使用两张卡，均分 GPU 专家头。长序列满足 P2P 条件时也会分担全局注意力 |
| `--expert-gpus 4 --cpu-heads 0` | 符合条件时自动启用四卡张量并行。所有专家在 GPU 计算，部分权重仍从主存加载 |

720P 长视频的全局注意力开销随序列长度的平方增长。单卡可以选择模型原生的 `--fps 12.5` 减少帧数。需要保留 25 fps 时，可指定 `--expert-gpus 2`、`4` 或 `8`。序列至少 12,288 行且主卡和各从卡支持双向 P2P 时，从首步第一层起按完整 GQA 组并行。分卡不改变每个查询的可见范围。`--cpu-heads auto` 的专家校准不影响注意力分配。其他情况由主卡计算注意力。

CPU 专家要求 Linux x86-64、GCC 12+、OpenMP 和 AVX-512 BF16/VL/BW、FMA。自动模式按进程可见物理核数和 CPU 配额估算线程数，手动模式默认 32 线程。`--cpu-threads N` 可显式限线程。GPU 数须整除 16 及剩余 GPU 专家头数。全部路由专家在 CPU 时，使用 1 张 GPU。混推保留原始 NVFP4 权重和 BF16 运算输入，使用 FP32 累加。CPU 和 GPU 的累加顺序、激活函数舍入存在差异，视频可能变化。

自动模式在首个 MoE 层试算一个头，预热后计时三次，取中位数估计不同切分的耗时。只有预期能节省超过 8% 的专家阶段时间才启用 CPU。分配在本次请求内保持不变。多卡按主卡测得的单头成本估算，其余 GPU 分得同样数量的头。CPU 不支持 BF16 或启用磁盘直读时，自动模式使用 GPU。指定数字会绕过校准。若需要重复同一设备布局和运算顺序，可从日志读取 `cpu-heads` 并固定该值。

### 四卡张量并行

沿用生成命令，指定 `--expert-gpus 4 --cpu-heads 0`。常规主存模式下，四卡计算能力相同、卡间均支持双向 P2P、视频至少 16,384 行且各卡可用显存满足工作区预算时，程序会打印 `TP4 head-sharded QKV and MoE`。启用 CPU 专家、自动分配、流式读盘或未满足其他条件时，四卡请求使用专家并行。

每卡计算 16 个查询头、2 个 KV 头和 4 个路由专家头，按输出通道切分 QKV 与专家输入投影。输出投影、共享前馈、稠密前馈和四路残差按序列行分工。音频、文本和最后一段视频由同一张卡处理。各卡交接完整的头和序列片段，保留点积的完整输入维度。FP32 门控投影和短音频、文本的多模态 QKV 计算保留原矩阵形状，减少 cuBLAS 更换归约顺序造成的差异。

主卡负责输入和输出适配器。引擎按各卡的激活、通信和临时计算空间分别估算可缓存的专家层数。

### 小内存部署

`--ssd-cache` 控制主存中保留多少 GPU 专家权重，`--cpu-heads` 控制多少专家头在 CPU 上计算。流式模式下使用 `--cpu-heads 0` 或 `auto` 时，CPU 负责读盘、缓存和传输调度，GPU 执行全部专家计算。需要 CPU 参与计算时可手动指定非零头数。

Linux 可用内存预算低于路由专家权重总量加 16 GiB（当前模型约 259 GiB）时自动启用流式读取。预算参考 `MemAvailable` 和 cgroup v1/v2 限额。主干和能放进显存的完整专家层优先常驻。其余 GPU 专家按层均分可用主存，首次读取时保留原始 NVFP4 数据，优先缓存块缩放和 W2。每次生成独立分配，单步任务跳过主存缓存。只有显存未常驻的权重会占用这部分主存。

默认预留 16 GiB 系统余量，分配前再次检查可用内存，内存不足时停止增长，余量低于 8 GiB 时逐层释放。缓存上限只包含 GPU 专家使用的主存权重。驱动、工作区、文件页缓存、传输缓冲和手动分给 CPU 的专家另计。64 GiB 机器建议先用默认值，也可显式设置 40 或 44 GiB。已有 `--stream-weights` 部署如需保持极低的常驻内存，请加 `--ssd-cache 0`。

```sh
build/fastmagi2-generate --model "$MODEL" --ssd-cache 44 --cpu-heads 0 \
    --prompt 'A red paper sailboat on a lake.' --width 512 --height 288 \
    --seconds 1.6 --fps 12.5 --steps 3 --output stream.mp4
```

读盘线程复用文件描述符，在首步比较两种并发深度。单卡最多 8 个读取线程，每线程两个 4 MiB 锁页缓冲区，多卡会减少每卡线程数。优先使用 `O_DIRECT`，文件系统不支持时回退到普通分块读。文本编码按层释放映射页。手动分给 CPU 的专家仍走文件映射，按层预读并释放。

首步读取所有 GPU 专家。后续对预测覆盖率低于 90% 的流式层，按近期路由合并预取连续的 W1、W2 区间。计算前汇总当前层所有分块的实际路由，补齐遗漏专家后再执行矩阵乘。若预取和补读成本超过顺序读取，暂时回到顺序读取。预测不参与 Top-K 选择，也不改权重、激活精度和累加顺序。

日志中 `expert reads` 和 `RAM hits` 分别报告每步各 GPU 请求的磁盘权重和主存缓存字节数。物理读盘量还受对齐、文件缓存及其他模型组件影响。`routed` 为实际专家覆盖率。请优先使用本地 NVMe。文件映射占用的虚拟地址空间不代表物理内存用量。

有权重时可以额外检查第一个 MoE 层的输出。多卡测试还会比较长序列注意力输出和 log-sum-exp。
四卡固定 0 个 CPU 专家头时，测试还会在支持 TP4 的机器上对比稠密层和 MoE 层计算后的完整残差状态。

```sh
build/check-placement "$MODEL" 1 16
build/check-placement "$MODEL" 1 0 --stream-weights
build/check-placement "$MODEL" 2 0
build/check-placement "$MODEL" 2 2
build/check-placement "$MODEL" 4 0
```

## 异步接口

```sh
build/fastmagi2 --model "$MODEL" --host 127.0.0.1 --port 8080 --output-dir outputs
```

另开终端提交请求。服务绑定非本机地址时需要 `--api-key-file`，客户端使用 Bearer 认证。

```sh
curl http://127.0.0.1:8080/v1/plugin
curl -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/videos \
  -d '{"prompt":"A boat on a blue lake","size":"512x288","seconds":1.6,"num_inference_steps":16}'
curl http://127.0.0.1:8080/v1/videos -F first_frame=@first.png \
  -F 'prompt=A boat on a blue lake' -F size=512x288 -F fps=12.5 -F seconds=1.6
```

- 通过 `GET /health`、`GET /v1/plugin` 和 `GET /v1/models` 检查服务和能力。FastPlugin 清单声明 `video.generate` 和 `video.animate`。
- 用 `GET /v1/videos` 列出任务，用 `GET /v1/videos/{id}` 查询。完成后通过 `GET /v1/videos/{id}/content` 下载。
- `POST /v1/videos/{id}/cancel` 取消排队任务。运行中的任务会在下一次阶段或采样步切换时结束。
- 图片请求使用 multipart 的 `first_frame` 或 `input_reference`，只接受一张 PNG 或 JPEG。服务端不接收用户指定的文件路径和 URL。请求总量上限 16 MiB。
- GPU 串行运行，最多 4 个等待任务。取消排队任务立即释放名额。进程最多保存 1024 条任务记录，达到上限后淘汰最早结束的记录。重启不恢复记录。淘汰和重启都保留磁盘上的成片。

## 计算路径和边界

Qwen3.5-27B 取第 62 层输出，主干使用 40 层联合注意力、四路 mHC 和 36 层多头 MoE，每个专家头从 256 个专家中选 8 个。Euler 采样分别使用视频 7 和音频 3 的时间偏移。TurboVAED 分窗口解码，EAR 负责双声道音频。

主模型按文件映射。常规路径采样至少两步且显存充足时，主干常驻 GPU，额外缓存部分原始专家层。TP4 保留按头切分的投影权重，按层读取各卡共用的其他主干权重。未常驻的专家使用传输流和事件预取，显存允许时用双缓冲。内存充足、至少三步且有 GPU 专家时尝试注册只读文件映射以异步传输，上限为当前可用内存预算的 40%。未注册的分片按普通内存传输。建议为文件缓存保留足够系统内存。

每个 GPU 一次仅将一个专家头的 NVFP4 权重临时展开为 BF16。Blackwell 配合 CUDA 12.8+ 使用 E2M1 转换，其他支持的架构使用查表。序列不超过 24,576 行时，先按完整路由跳过未命中专家的解包。更长的序列按块计算，磁盘预取需要时先汇总各块的实际路由。

GPU 路由专家的 W1 和激活使用同一个 Tensor Core 内核，FP32 累加后保留两次 BF16 舍入，省去每个满分块 1.5 GiB 的临时张量。路由仍按原始分数选择 8 个专家，分数相同时优先选择编号小的专家。未启用会量化激活的 FP4×FP4 乘法。超长序列仍受注意力计算和激活显存限制。

W1 解包时将 64 行门控和 64 行上投影权重配对，按 32 个输入通道分片，直接写入适合 Tensor Core 加载的布局。计算内核展开全部 16 个分片，使用三级异步拷贝流水。原始 NVFP4 文件和缓存格式不变，无需离线转换或额外的权重副本。

W2 按各专家收到的行数合批执行。GPU 工作线程首次运行时校准本机 cuBLAS 的累加顺序，匹配成功的形状使用分组 Tensor Core 内核。单行、超过 4,096 行、无法唯一匹配或各输出行的累加顺序不一致时保留逐专家 cuBLAS。这里的行数按单个专家在当前分块里的实际命中数计算。校准与 CPU 专家自动分配相互独立，固定 `--cpu-heads` 也会校准 GPU 的 W2。

当前没有参考视频或参考音频条件、尾帧控制及提示词增强。噪声生成器、浮点舍入和图像缩放与上游存在差别，同一种子不会逐帧复现官方实现。未完成与 BF16 基准的数值或主观一致性验证。

`python3 tools/compare.py` 估算相近时长下与 [FastH3](https://github.com/ztxz16/fasth3/tree/ab5f063) 的主干矩阵运算量。它计算线性层和全注意力，未包含编解码、数据搬运、归一化和路由开销，不能用作耗时比。

参考 [MAGI-2 推理实现](https://github.com/SandAI-org/MAGI-2) 和 [模型转换说明](https://huggingface.co/mesmertech/MAGI-2-NVFP4)。来源及使用条款见 [NOTICE](NOTICE)、[MAGI 模型协议](third_party/magi/LICENSE)、[第三方声明](third_party/FastH3.txt) 及各权重仓库。
