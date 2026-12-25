"""
训练工具函数集合
"""
import os
import sys
__package__ = "trainer"
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT_DIR)
import ast
import csv
from datetime import datetime
import operator
import random
import re
import time
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from model.model import MokioMindForCausalLM

# ======== 模型参数量 ========
def get_model_params(model, config):
    total = sum(p.numel() for p in model.parameters()) / 1e6
    n_routed = getattr(config, 'n_routed_experts', getattr(config, 'num_experts', 0))
    n_active = getattr(config, 'num_experts_per_tok', 0)
    n_shared = getattr(config, 'n_shared_experts', 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if active < total: Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')
    else: Logger(f'Model Params: {total:.2f}M')


# ======== 主进程判断 ========
def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


# ======== 日志 ========
def Logger(content):
    if is_main_process():
        print(content)


# ======== 混合精度类型 ========
def resolve_dtype(dtype, device):
    if dtype != "bfloat16" or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return dtype
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return dtype
    Logger(f"{torch.cuda.get_device_name(device)} 不原生支持 bfloat16，已回退为 float16")
    return "float16"


# ======== 学习率 ========
def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    # Training loops pass one-based steps; step 0 is before the first update.
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))


# ======== 分布式初始化 ========
def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


# ======== 随机种子 ========
def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======== 断点保存与续训 ========
def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None, epoch=0, step=0, wandb=None, save_dir=os.path.join(ROOT_DIR, 'checkpoints'), **kwargs):
    os.makedirs(save_dir, exist_ok=True)
    moe_path = '_moe' if lm_config.use_moe else ''
    ckp_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}.pth'
    resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth'

    if model is not None:
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        state_dict = {k: v.cpu() for k, v in raw_model.state_dict().items()}
        ckp_tmp = ckp_path + '.tmp'
        torch.save({k: v.half() for k, v in state_dict.items()}, ckp_tmp)
        os.replace(ckp_tmp, ckp_path)
        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)

        resume_data = {
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'step': step,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,
            'wandb_id': wandb_id
        }
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, '_orig_mod', raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value

        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:  # 加载模式
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location='cpu')
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')
            return ckp_data
        return None


# ======== 训练输出目录 (<年月日>-<第几次>) 与权重定位 ========
_RUN_DIR_PATTERN = re.compile(r"^(\d{8})-(\d+)$")


def create_run_dir(base_out_dir: str, date_str: str = None) -> str:
    """在 base_out_dir 下自动创建形如 20261209-1, 20261209-2 的当次训练专属目录（兼容 DDP 多卡同步）。"""
    norm_base = os.path.normpath(base_out_dir)
    # 如果传入的已经是 <年月日>-<第几次> 目录，则直接使用，不再嵌套
    if _RUN_DIR_PATTERN.match(os.path.basename(norm_base)):
        if is_main_process():
            os.makedirs(norm_base, exist_ok=True)
        return norm_base

    chosen_dir = None
    if is_main_process():
        os.makedirs(norm_base, exist_ok=True)
        today = date_str or datetime.now().strftime("%Y%m%d")
        max_idx = 0
        for entry in os.listdir(norm_base):
            full_entry = os.path.join(norm_base, entry)
            if os.path.isdir(full_entry):
                m = _RUN_DIR_PATTERN.match(entry)
                if m and m.group(1) == today:
                    max_idx = max(max_idx, int(m.group(2)))
        chosen_dir = os.path.join(norm_base, f"{today}-{max_idx + 1}")
        os.makedirs(chosen_dir, exist_ok=True)

    if dist.is_initialized():
        obj_list = [chosen_dir]
        dist.broadcast_object_list(obj_list, src=0)
        chosen_dir = obj_list[0]

    return chosen_dir


def resolve_weight_path(save_dir: str, weight_filename: str) -> str:
    """优先从 save_dir 下最新的 <年月日>-<第几次> 子目录定位权重，若无则回退到 save_dir 根目录。"""
    direct_path = os.path.join(save_dir, weight_filename)
    if _RUN_DIR_PATTERN.match(os.path.basename(os.path.normpath(save_dir))):
        return direct_path

    if os.path.isdir(save_dir):
        candidates = []
        for entry in os.listdir(save_dir):
            m = _RUN_DIR_PATTERN.match(entry)
            if m:
                candidate_file = os.path.join(save_dir, entry, weight_filename)
                if os.path.isfile(candidate_file):
                    candidates.append(((int(m.group(1)), int(m.group(2))), candidate_file))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]

    return direct_path


def _is_notebook_kernel() -> bool:
    """检测当前是否运行在 Jupyter / Google Colab / Kaggle 等交互式 Notebook 内核中。"""
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return False
        cls_name = ip.__class__.__name__
        mod_name = ip.__class__.__module__
        if "google.colab" in mod_name or cls_name == "ZMQInteractiveShell":
            return True
        return "IPKernelApp" in ip.config
    except Exception:
        return False


# ======== 训练 Loss & LR 记录与双图绘制 ========
class TrainingMetricsRecorder:
    """记录每步的 Loss 和学习率，支持本地保存双子图及在 Jupyter/Colab 单元格内实时动态刷新。"""

    def __init__(self, history=None):
        # 每条记录为 dict: {"step": int, "epoch": int, "loss": float, "lr": float}
        self.history = list(history) if history else []
        self._in_notebook = _is_notebook_kernel()
        self._display_handle = None
        self._display_id = f"mokiomind_live_plot_{int(time.time() * 1000)}"
        self._last_plot_ts = 0.0

    def record(self, step: int, epoch: int, loss: float, lr: float):
        self.history.append(
            {
                "step": int(step),
                "epoch": int(epoch),
                "loss": float(loss),
                "lr": float(lr),
            }
        )

    def save_csv(self, csv_path: str):
        if not self.history:
            return
        tmp_path = csv_path + ".tmp"
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "epoch", "loss", "lr"])
            writer.writeheader()
            writer.writerows(self.history)
        os.replace(tmp_path, csv_path)

    def plot(self, save_path: str, title: str = "MokioMind Training"):
        if not self.history:
            return

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        from matplotlib.ticker import ScalarFormatter

        cjk_candidates = [
            "Microsoft YaHei",
            "SimHei",
            "PingFang SC",
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "WenQuanYi Micro Hei",
            "Source Han Sans CN",
            "Droid Sans Fallback",
            "Arial Unicode MS",
        ]
        available_fonts = {f.name for f in font_manager.fontManager.ttflist}
        matched_cjk = [f for f in cjk_candidates if f in available_fonts]
        has_cjk = len(matched_cjk) > 0

        # Colab 原生 Linux 环境默认通常无中文字体：有中文字体时用中文标签，无中文字体时自动切英文防乱码方框
        plt.rcParams["font.sans-serif"] = matched_cjk + ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        steps = [item["step"] for item in self.history]
        losses = [item["loss"] for item in self.history]
        lrs = [item["lr"] for item in self.history]

        fig, (ax_loss, ax_lr) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
        if not has_cjk:
            # 将可能含中文的默认标题转为纯英文，避免 Colab 上出现 □□□ 方框
            title = re.sub(r"[^\x00-\x7F]+", "Training Monitor", title).strip()
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

        # ---- 左图：Loss 曲线（原始波动 + EMA 平滑趋势） ----
        raw_label = "Step Loss（原始）" if has_cjk else "Raw Step Loss"
        ema_label = "Loss（EMA 平滑趋势）" if has_cjk else "Loss (EMA Smoothed)"
        if len(steps) >= 8:
            ax_loss.plot(
                steps,
                losses,
                color="#60a5fa",
                alpha=0.35,
                linewidth=1.0,
                label=raw_label,
            )
            ema_losses = []
            ema_val = losses[0]
            smoothing = 0.9 if len(steps) >= 30 else 0.7
            for val in losses:
                ema_val = smoothing * ema_val + (1.0 - smoothing) * val
                ema_losses.append(ema_val)
            ax_loss.plot(
                steps,
                ema_losses,
                color="#1d4ed8",
                linewidth=2.0,
                label=ema_label,
            )
        else:
            ax_loss.plot(
                steps,
                losses,
                color="#1d4ed8",
                marker="o",
                markersize=4,
                linewidth=2.0,
                label="Step Loss",
            )

        loss_title = (
            f"Loss 收敛曲线（初值: {losses[0]:.4f} → 末值: {losses[-1]:.4f}，最低: {min(losses):.4f}）"
            if has_cjk
            else f"Training Loss (Start: {losses[0]:.4f} -> End: {losses[-1]:.4f}, Min: {min(losses):.4f})"
        )
        step_xlabel = "Step（训练步数）" if has_cjk else "Training Step"
        ax_loss.set_title(loss_title, fontsize=10.5)
        ax_loss.set_xlabel(step_xlabel)
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, linestyle="--", alpha=0.35)
        ax_loss.legend(frameon=True, fontsize=9)

        # ---- 右图：Learning Rate 变化曲线 ----
        marker_style = "o" if len(steps) < 8 else None
        ax_lr.plot(
            steps,
            lrs,
            color="#d97706",
            marker=marker_style,
            markersize=4,
            linewidth=2.0,
            label="Learning Rate",
        )
        ax_lr.fill_between(steps, lrs, color="#f59e0b", alpha=0.12)
        lr_title = (
            f"学习率（LR）调度曲线（峰值: {max(lrs):.2e} → 末值: {lrs[-1]:.2e}）"
            if has_cjk
            else f"Learning Rate Schedule (Peak: {max(lrs):.2e} -> End: {lrs[-1]:.2e})"
        )
        ax_lr.set_title(lr_title, fontsize=10.5)
        ax_lr.set_xlabel(step_xlabel)
        ax_lr.set_ylabel("Learning Rate")
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        ax_lr.yaxis.set_major_formatter(formatter)
        ax_lr.grid(True, linestyle="--", alpha=0.35)
        ax_lr.legend(frameon=True, fontsize=9)

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        root_no_ext, ext = os.path.splitext(save_path)
        tmp_img = f"{root_no_ext}.tmp{ext or '.png'}"
        fig.savefig(tmp_img, bbox_inches="tight")
        plt.close(fig)
        os.replace(tmp_img, save_path)

    def _refresh_notebook_display(self, img_path: str):
        """在 Jupyter / Colab 输出区原地刷新双曲线图（不清空下方的训练文字日志）。"""
        if not self._in_notebook or not os.path.isfile(img_path):
            return
        try:
            from IPython.display import Image as IPyImage, display

            img_obj = IPyImage(filename=img_path)
            if self._display_handle is None:
                self._display_handle = display(img_obj, display_id=self._display_id)
            else:
                self._display_handle.update(img_obj)
        except Exception:
            pass

    def save_all(
        self,
        run_dir: str,
        title: str = "MokioMind Training",
        min_interval_sec: float = 0.0,
        refresh_notebook: bool = True,
    ) -> str:
        now = time.time()
        img_path = os.path.join(run_dir, "loss_lr_curve.png")
        if min_interval_sec > 0 and (now - self._last_plot_ts) < min_interval_sec:
            return img_path

        os.makedirs(run_dir, exist_ok=True)
        csv_path = os.path.join(run_dir, "train_metrics.csv")
        self.save_csv(csv_path)
        self.plot(img_path, title=title)
        self._last_plot_ts = time.time()
        if refresh_notebook:
            self._refresh_notebook_display(img_path)
        return img_path


# ======== 模型初始化 ========
def init_model(lm_config, from_weight='pretrain', tokenizer_path=os.path.join(ROOT_DIR, 'model'), save_dir=os.path.join(ROOT_DIR, 'out'), device='cuda'):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = MokioMindForCausalLM(lm_config)

    if from_weight!= 'none':
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_filename = f'{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        weight_path = resolve_weight_path(save_dir, weight_filename)
        Logger(f'加载基础权重: {weight_path}')
        weights = torch.load(weight_path, map_location=device)
        # 权重缺键、多键或形状不匹配时直接报错，避免用不完整的权重开始训练。
        model.load_state_dict(weights, strict=True)

    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer


# ======== 每个 epoch 的确定性随机排列（保证断点续训仍按同一打乱顺序继续） ========
def build_epoch_shuffled_indices(dataset_len: int, epoch: int, seed: int = 42) -> list:
    """返回某个 epoch 的确定性随机索引排列。

    单进程训练与断点续训共用同一份排列：
    - 从头训练：SkipBatchSampler 从第 0 批开始遍历该排列；
    - 断点续训：跳过的前 skip_batches 批正是之前已经训练过的数据，
      剩余批次仍保持随机顺序，不会退化成按数据集原始顺序读取。
    """
    generator = torch.Generator()
    generator.manual_seed(seed + epoch)
    return torch.randperm(dataset_len, generator=generator).tolist()


# ======== 跳过批次采样器 ========
class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


# ======== 奖励模型 ========
class LMForRewardModel:
    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        message_context = f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)


# ======== 数学表达式安全求值 ========
def safe_math_eval(expression):
    """对模型生成的数学表达式求值：支持 + - * / // % **、math 白名单函数与 pi/e/tau 常量。"""
    def pow_guard(base, exp):  # 幂运算统一走这里，拦截 9**9**9 / 10**99999 这类把进程算死的输入
        if abs(exp) > 1e4 or (abs(base) > 1 and abs(exp) * math.log10(abs(base)) > 100): raise ValueError('幂运算结果过大')
        return base ** exp
    def resolve(node):  # 同时兼容 sqrt(4) 与 math.sqrt(4) 两种写法
        if isinstance(node, ast.Name): return node.id
        if isinstance(node, ast.Attribute) and getattr(node.value, 'id', '') == 'math': return node.attr
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float): return node.value
        name = resolve(node)
        if name in consts: return consts[name]
        if isinstance(node, ast.UnaryOp): return unary_ops[type(node.op)](walk(node.operand))
        if isinstance(node, ast.BinOp): return bin_ops[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.Call) and not node.keywords: return funcs[resolve(node.func)](*map(walk, node.args))
        raise ValueError(f'不支持的表达式语法: {type(node).__name__}')
    consts = {'pi': math.pi, 'e': math.e, 'tau': math.tau}
    funcs = {'pow': pow_guard, **{n: getattr(math, n) for n in 'sqrt exp log log2 log10 sin cos tan asin acos atan atan2 sinh cosh tanh floor ceil trunc fabs fmod hypot gcd degrees radians'.split()}}
    bin_ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: pow_guard}
    unary_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    chars = str.maketrans({'^': '**', '×': '*', '÷': '/', '−': '-', '²': '**2', '³': '**3', '（': '(', '）': ')'})
    expr = str(expression).translate(chars).strip()
    if not expr or len(expr) > 512: raise ValueError('表达式为空或过长')
    try:
        return walk(ast.parse(expr, mode='eval').body)
    except (KeyError, SyntaxError, TypeError):
        raise ValueError('不支持的表达式语法') from None


# ======== 重复惩罚 ========
def rep_penalty(text, n=3, cap=0.5):
    cjk = ("\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
           "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f")
    toks = re.findall(rf"[{cjk}]|[^\W{cjk}]+|[^\w\s]", text.lower())
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams)) if grams else 0.0
