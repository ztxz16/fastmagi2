# FastMAGI2

MAGI-2 NVFP4 的独立 C++17 / CUDA 推理引擎，当前为开发版。支持单卡、多卡专家并行和 CPU/GPU 混合推理。可生成带音轨的文生视频和首帧图生视频，输出 H.264 + 44.1 kHz 双声道 AAC 的 MP4。推理、构建和服务都无需 Python、Torch、Diffusers 或正在运行的 FastLLM 实例。

## 构建

Linux、CMake 3.24+、C++17、CUDA Toolkit 12、cuBLAS、OpenSSL 开发头文件和 libcrypto、支持 libx264 和 AAC 的 FFmpeg。建议在本地高速盘放权重。当前验证设备为 RTX PRO 5000 72GB Blackwell，CUDA 12.9。BF16 路径要求 SM80 及以上，SM80 无 OpenMP 配置已通过编译，其他架构尚未实机验证。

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

## 专家放置

命令行生成和 HTTP 服务支持以下启动参数。默认单卡，所有专家在 GPU 上执行。

| 选项 | 作用 |
| --- | --- |
| `--cpu-heads auto` | 常规模式下按首个 MoE 层实测成本分配专家。流式读取时自动选 0 个 CPU 专家头 |
| `--stream-weights` | 强制启用小内存路径，按可用主存自动配置专家缓存 |
| `--ssd-cache auto\|GiB` | 默认自动。非负整数会启用流式读取并限制专家主存缓存，0 关闭主存缓存。多卡共用总预算 |
| `--cpu-heads 4 --cpu-threads 120` | 最后 4 个专家头在 CPU 上计算，前 12 个在 GPU 上并行计算 |
| `--cpu-heads 16 --cpu-threads 120` | 全部路由专家由 CPU 计算，释放显存。主干、共享专家和路由仍由 GPU 计算 |
| `--expert-gpus 2` | 从 `--device` 指定的可见设备起，连续使用两张卡，均分 GPU 专家头 |

CPU 专家要求 Linux x86-64、GCC 12+、OpenMP 和 AVX-512 BF16/VL/BW、FMA。自动模式按进程可见物理核数和 CPU 配额估算线程数，手动模式默认 32 线程。`--cpu-threads N` 可显式限线程。GPU 数须整除 16 及剩余 GPU 专家头数。全部路由专家在 CPU 时，使用 1 张 GPU。混推保留原始 NVFP4 权重和 BF16 运算输入，使用 FP32 累加。CPU 和 GPU 的累加顺序、激活函数舍入存在差异，视频可能变化。

自动模式在首个 MoE 层试算一个头，预热后计时三次，取中位数估计不同切分的耗时。只有预期能节省超过 8% 的专家阶段时间才启用 CPU。分配在本次请求内保持不变。多卡按主卡测得的单头成本估算，其余 GPU 分得同样数量的头。CPU 不支持 BF16 或启用磁盘直读时，自动模式使用 GPU。指定数字会绕过校准。若需要重复同一设备布局和运算顺序，可从日志读取 `cpu-heads` 并固定该值。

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

```sh
build/check-placement "$MODEL" 1 16
build/check-placement "$MODEL" 1 0 --stream-weights
build/check-placement "$MODEL" 2 0
build/check-placement "$MODEL" 2 2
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

主模型按文件映射。采样至少两步且显存充足时，主干常驻 GPU，额外缓存部分原始专家层。其余专家使用传输流和事件预取，显存允许时用双缓冲。内存充足、至少三步且有 GPU 专家时尝试注册只读文件映射以异步传输，上限为当前可用内存预算的 40%。未注册的分片按普通内存传输。建议为文件缓存保留足够系统内存。

每个 GPU 一次仅将一个专家头的 NVFP4 权重临时展开为 BF16。Blackwell 配合 CUDA 12.8+ 使用 E2M1 转换，其他支持的架构使用查表。W1 可用 cuBLAS 12.5+ Grouped GEMM，W2 保留逐专家计算。未启用会量化激活的 FP4×FP4 乘法。全注意力保留完整序列，至少 12,288 行且主卡与各从卡支持双向 P2P 时，可在 2、4、8 卡间按 GQA 组并行。超长序列仍受注意力计算和激活显存限制。

当前没有参考视频或参考音频条件、尾帧控制及提示词增强。噪声生成器、浮点舍入和图像缩放与上游存在差别，同一种子不会逐帧复现官方实现。未完成与 BF16 基准的数值或主观一致性验证。

`python3 tools/compare.py` 估算相近时长下与 [FastH3](https://github.com/ztxz16/fasth3/tree/ab5f063) 的主干矩阵运算量。它计算线性层和全注意力，未包含编解码、数据搬运、归一化和路由开销，不能用作耗时比。

参考 [MAGI-2 推理实现](https://github.com/SandAI-org/MAGI-2) 和 [模型转换说明](https://huggingface.co/mesmertech/MAGI-2-NVFP4)。来源及使用条款见 [NOTICE](NOTICE)、[MAGI 模型协议](third_party/magi/LICENSE)、[第三方声明](third_party/FastH3.txt) 及各权重仓库。
