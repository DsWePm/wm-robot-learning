"""将原生 Muon 用于 Transformer 内部矩阵，其余参数用 AdamW，并协调 AMP、调度与续训状态。"""

import math

import torch


def validate_optimizer_settings(settings):
    """校验优化器类型与待确认的 Muon 学习率；不构造模型、不分配优化器状态或更新参数。"""
    specification = settings.get("optimizer", {"name": "adamw"})
    name = specification.get("name", "adamw")
    if name not in {"adamw", "muon"}:
        raise ValueError(f"未知优化器：{name}")
    if name == "muon":
        rate = specification.get("lr")
        if rate is None:
            raise ValueError("Muon 代码已接入，但 train.optimizer.lr 尚未确认；当前只允许无更新验证，不得开训。")
        if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate < 0:
            raise ValueError("Muon 学习率必须是非负有限数。")
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("当前 PyTorch 没有原生 Muon；不能悄悄退回 AdamW。")
    return specification


def partition_parameters(model):
    """仅将 Transformer 层内二维矩阵分给 Muon；嵌入、输入输出层、偏置及归一化交给 AdamW。"""
    muon, auxiliary = [], []
    seen = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            raise ValueError(f"发现重复的可训练参数：{name}")
        seen.add(id(parameter))
        group = muon if name.startswith("transformer.blocks.layers.") and parameter.ndim == 2 else auxiliary
        group.append((name, parameter))
    if not muon or not auxiliary:
        raise ValueError("Muon 与 AdamW 两组均须有参数，请检查模型命名和冻结范围。")
    return muon, auxiliary


class EqualRateMuon(torch.optim.Optimizer):
    """保留 PyTorch Muon 的动量和正交化，只取消矩阵形状对学习率的额外乘数。"""

    def __init__(self, params, **options):
        """借助原生构造器检查二维矩阵和选项，显式保存本次更新不按长宽比缩放。"""
        native = torch.optim.Muon(list(params), **options)
        super().__init__(native.param_groups, dict(native.defaults))
        for group in self.param_groups:
            group["adjust_lr_fn"] = "identity"

    @staticmethod
    def direction(grad, momentum_buffer, group):
        """读取梯度与已累计的动量，计算方向和等值学习率，不改动模型、缓冲或调度。"""
        from torch.optim._muon import _zeropower_via_newtonschulz

        if group["adjust_lr_fn"] != "identity":
            raise ValueError("等学习率对照不能恢复带矩阵缩放的优化器状态。")
        update = grad.lerp(momentum_buffer, group["momentum"]) if group["nesterov"] else momentum_buffer
        direction = _zeropower_via_newtonschulz(
            update, group["ns_coefficients"], group["ns_steps"], group["eps"])
        return direction, group["lr"]

    @torch.no_grad()
    def step(self, closure=None):
        """对所有二维形状使用同一步调度值做衰减和更新，动量公式沿用 PyTorch Muon。"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1 - group["momentum"])
                direction, lr = self.direction(grad, buf, group)
                parameter.mul_(1 - lr * group["weight_decay"])
                parameter.add_(direction, alpha=-lr)
        return loss


class MuonWithAdamW(torch.optim.Optimizer):
    """以一个外层优化器协调两组原生算法，让 AMP 对全部参数一起判定是否跳过更新。"""

    def __init__(self, model, settings):
        """按明确配置建立原生 Muon 和辅助 AdamW，保留参数名以核验保存与恢复的分组。"""
        specification = validate_optimizer_settings(settings)
        muon, auxiliary = partition_parameters(model)
        self.parameter_names = {"muon": [name for name, _ in muon], "adamw": [name for name, _ in auxiliary]}
        options = {key: value for key, value in specification.items() if key != "name"}
        options.setdefault("weight_decay", settings["weight_decay"])
        implementation = torch.optim.Muon
        if options.get("adjust_lr_fn") == "identity":
            options.pop("adjust_lr_fn")
            implementation = EqualRateMuon
        self.muon = implementation([parameter for _, parameter in muon], **options)
        self.adamw = torch.optim.AdamW([parameter for _, parameter in auxiliary],
                                       lr=settings["lr"], weight_decay=settings["weight_decay"])
        super().__init__(self.muon.param_groups + self.adamw.param_groups, {})
        self.param_groups[0]["algorithm"] = "muon"
        self.param_groups[1]["algorithm"] = "adamw"
        if self.param_groups[0] is not self.muon.param_groups[0] or self.param_groups[1] is not self.adamw.param_groups[0]:
            raise RuntimeError("外层参数组必须与原生优化器共享同一对象，确保调度学习率真实生效。")

    @torch.no_grad()
    def step(self, closure=None):
        """执行一次协调更新；GradScaler 在调用本方法前已对两组一起检查非有限梯度。"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.muon.step()
        self.adamw.step()
        return loss

    def state_dict(self):
        """保存两种算法各自的状态、格式版本及参数名，禁止误当作旧 AdamW 状态恢复。"""
        return {"format": "muon_with_adamw_v1", "parameter_names": self.parameter_names,
                "muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state_dict):
        """只恢复同模型同分组的联合优化器状态，并重新连接调度和 AMP 所用的参数组。"""
        if state_dict.get("format") != "muon_with_adamw_v1" or state_dict.get("parameter_names") != self.parameter_names:
            raise ValueError("Muon 续训需要同一参数分组；不能载入旧 AdamW 动量或不同模型状态。")
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])
        self.param_groups = self.muon.param_groups + self.adamw.param_groups


def build_joint_optimizer(model, settings):
    """按配置选择联合 Muon 或历史 AdamW；历史配置缺少类型时保持原有算法。"""
    specification = validate_optimizer_settings(settings)
    if specification.get("name", "adamw") == "muon":
        return MuonWithAdamW(model, settings)
    return torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
