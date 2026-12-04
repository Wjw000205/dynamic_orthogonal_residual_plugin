"""Collapse an actual inlined JIT tensor dependency graph into module/functional regions."""
from itertools import groupby
from pathlib import Path

import torch
from torch import nn

from native import sha
from oci_net import Geometry, OCINet
from oci_study import ROOT


class Trace(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self,x,b,u,owner):
        return self.net(x,b,Geometry(u,owner,6))


def scope(node):
    leaf = node.scopeName().split("/")[-1]
    if leaf.startswith("__module.net.blocks."):
        return ".".join(leaf.split(".")[2:4])
    return leaf.removeprefix("__module.net.").split(".")[0]


def main():
    path = ROOT/"runs/2027/full/selected.pt"
    torch.manual_seed(161)
    x,b = torch.randn(2,96,4),torch.randn(2,16,1)
    u = torch.linalg.qr(torch.randn(2,16,8))[0]
    owner = torch.tensor([0,0,1,1,2,3,4,5]).expand(2,-1)
    net = Trace(OCINet.load(path)).eval()
    args = (x,b,u,owner)
    with torch.no_grad():
        tracer = torch.jit.trace(net,args,check_trace=False)
        torch.testing.assert_close(tracer(*args),net(*args))
    graph = tracer.inlined_graph
    runs = [(key,list(nodes)) for key,nodes in groupby(
        (n for n in graph.nodes() if n.kind().startswith("aten::")),scope)]
    names = {"encoder":"历史 patch、通道聚合、未来 query → Z","initial":"线性初始场 ρ",
             "blocks.0":"交互块 1 · 描述、边、向量消息与生成","blocks.1":"交互块 2 · 描述、边、向量消息与生成",
             "radial":"有符号径向标量"}
    annotations = iter(["有效列与组件掩码","投影 a₀、单位方向与组件几何","联合更新差 v、最终描述输入",
                        "有效组件集合均值","联合切向投影、径向合成与 B + Uâ"])
    owner_of_node, labels = {},{}
    for i,(key,nodes) in enumerate(runs):
        label = names.get(key)
        if key=="__module":
            label=next(annotations)
        elif key=="blocks.1" and len(nodes)==3:
            label="复用第 2 块 φ 计算最终描述"
        if label is None:
            raise ValueError(key)
        group = f"g{i}"
        labels[group]=f"{label} ({len(nodes)} ops)"
        for n in nodes:
            owner_of_node[n] = group
    dependencies = {v.debugName():{name} for v,name in zip(list(graph.inputs())[1:],["X","B","U","owner"])}
    edges = set()
    for n in graph.nodes():
        sources = set().union(*(dependencies.get(v.debugName(),set()) for v in n.inputs()))
        if n in owner_of_node:
            group = owner_of_node[n]
            edges.update((s,group) for s in sources if s!=group)
            sources = {group}
        for v in n.outputs():
            dependencies[v.debugName()] = sources
    lines = ["# OCI-Net 实际前向图","","图由已选 2027 模型的 TorchScript inlined graph 生成。节点合并连续的模块或张量运算，边从实际数据依赖提取。示例为 H=16、K=6、R=8，图中文字给出区域语义与追踪到的 ATen 操作数。","","~~~mermaid","flowchart TD"]
    for key,label in labels.items():
        lines.append(f'    {key}["{label}"]')
    lines.extend(f"    {s} --> {t}" for s,t in sorted(edges))
    lines.extend(["~~~","","模型 SHA-256 为 `"+sha(path)+"`。推理中的冻结路由根据 X、B 选择 U 与 owner。网络图从选定几何开始。",""])
    (ROOT/"architecture.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()

