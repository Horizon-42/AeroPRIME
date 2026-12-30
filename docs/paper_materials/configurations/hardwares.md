# Hardware and software of the training environment

所有训练和实验都在一台工作站上运行（工作站）。下表的信息读取于 2026-10-31。

## 1 Hardware

| Item | Value |
|---|---|
| CPU | Intel Core i7-14700 (20 cores, 28 threads) |
| Memory | 32 GB |
| GPU | 1 × NVIDIA GeForce RTX 4060, 8 GB |
| Storage | 512 GB NVMe SSD |

## 2 Software

| Item | Version |
|---|---|
| Operating system | Ubuntu 22.04 LTS (Linux 6.5) |
| Python | 3.12 |
| PyTorch | 2.11 (CUDA 12.8, cuDNN 9.23) |
| NVIDIA driver | 580.95 |
| NumPy / SciPy / pandas | 2.5 / 1.18 / 3.0 |
| OpenAP (aircraft performance) | 2.4 |
| traffic / pyopensky (ADS-B download and processing) | 2.13 / 2.16 |
| cifparse (FAA CIFP, ARINC 424) | 2.0.9 |
| pyproj (geodesy) | 3.7 |
| CasADi + IPOPT (optimisation baseline) | 3.7 |

## 3 How the hardware is used

- Stage B（prior）：训练在 GPU 上，单进程；每个进程一个 CPU 线程（`OMP_NUM_THREADS=1`）。
- Stage C / D（GRPO）：生成句子（speaking）由几个 GPU worker 和多个 CPU worker 并行完成，部分 batch 在 CPU 上说；参数更新在 GPU 上。具体 worker 数按每个 campaign 的显存/内存 profile 决定（如 D235：3 个 GPU worker，12 个 CPU worker）。
- Executor（3-DOF 质点模型）与判官在 PyTorch 中批量运行，和生成句子在同一设备上。

## 4 Sentence for the paper

> All models were trained on a single workstation with an Intel Core i7-14700 CPU (20 cores), 32 GB of memory and
> one NVIDIA GeForce RTX 4060 GPU (8 GB), running Ubuntu 22.04, Python 3.12 and PyTorch 2.11 with CUDA 12.8.
