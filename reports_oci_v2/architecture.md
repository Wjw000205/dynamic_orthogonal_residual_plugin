# 正式模型的实际前向图

从 CPU float32 已选模型的 TorchScript inlined graph 合并连续执行区域。边来自实际张量依赖，节点括号内是 ATen 操作数。U、owner 和 state 来自固定路由。此图使用示例形状，未将 trace 用于部署。

## base_only

~~~mermaid
flowchart TD
    g0["encoder (84)"]
    g1["tensor operations (14)"]
    g2["initial (1)"]
    g3["tensor operations (2)"]
    g4["base (8)"]
    g5["tensor operations (4)"]
    B --> g0
    B --> g1
    B --> g5
    U --> g1
    X --> g0
    g0 --> g1
    g0 --> g2
    g1 --> g3
    g1 --> g4
    g1 --> g5
    g2 --> g3
    g3 --> g5
    g4 --> g5
    owner --> g1
    state --> g1
~~~

## role_full

~~~mermaid
flowchart TD
    g0["encoder (84)"]
    g1["tensor operations (5)"]
    g2["initial (1)"]
    g3["tensor operations (2)"]
    g4["structured (42)"]
    g5["structured.blocks.0 (82)"]
    g6["structured.blocks.1 (82)"]
    g7["structured (23)"]
    g8["structured.blocks.1 (3)"]
    g9["structured (12)"]
    g10["structured.radial (3)"]
    g11["structured (13)"]
    g12["tensor operations (5)"]
    B --> g0
    B --> g12
    U --> g1
    U --> g4
    X --> g0
    g0 --> g2
    g0 --> g4
    g1 --> g12
    g1 --> g3
    g10 --> g11
    g11 --> g12
    g2 --> g3
    g3 --> g12
    g3 --> g4
    g4 --> g5
    g4 --> g6
    g4 --> g7
    g4 --> g9
    g5 --> g6
    g6 --> g7
    g7 --> g11
    g7 --> g8
    g8 --> g9
    g9 --> g10
    g9 --> g11
    owner --> g1
    owner --> g4
~~~

## cross_refine

~~~mermaid
flowchart TD
    g0["encoder (84)"]
    g1["tensor operations (14)"]
    g2["initial (1)"]
    g3["tensor operations (2)"]
    g4["base (8)"]
    g5["tensor operations (1)"]
    g6["structured (42)"]
    g7["structured.context (3)"]
    g8["structured (2)"]
    g9["structured.blocks.0 (82)"]
    g10["structured.blocks.1 (82)"]
    g11["structured (23)"]
    g12["structured.blocks.1 (3)"]
    g13["structured (12)"]
    g14["structured.radial (3)"]
    g15["structured (13)"]
    g16["tensor operations (5)"]
    B --> g0
    B --> g1
    B --> g16
    U --> g1
    U --> g6
    X --> g0
    g0 --> g1
    g0 --> g2
    g0 --> g6
    g1 --> g16
    g1 --> g3
    g1 --> g4
    g1 --> g7
    g10 --> g11
    g11 --> g12
    g11 --> g15
    g12 --> g13
    g13 --> g14
    g13 --> g15
    g14 --> g15
    g15 --> g16
    g2 --> g3
    g3 --> g5
    g4 --> g5
    g5 --> g16
    g5 --> g6
    g6 --> g10
    g6 --> g11
    g6 --> g13
    g6 --> g8
    g6 --> g9
    g7 --> g8
    g8 --> g10
    g8 --> g11
    g8 --> g9
    g9 --> g10
    owner --> g1
    owner --> g6
    state --> g1
~~~

## self_refine

~~~mermaid
flowchart TD
    g0["encoder (84)"]
    g1["tensor operations (14)"]
    g2["initial (1)"]
    g3["tensor operations (2)"]
    g4["base (8)"]
    g5["tensor operations (1)"]
    g6["structured (42)"]
    g7["structured.context (3)"]
    g8["structured (2)"]
    g9["structured.blocks.0 (86)"]
    g10["structured.blocks.1 (86)"]
    g11["structured (23)"]
    g12["structured.blocks.1 (3)"]
    g13["structured (12)"]
    g14["structured.radial (3)"]
    g15["structured (13)"]
    g16["tensor operations (5)"]
    B --> g0
    B --> g1
    B --> g16
    U --> g1
    U --> g6
    X --> g0
    g0 --> g1
    g0 --> g2
    g0 --> g6
    g1 --> g16
    g1 --> g3
    g1 --> g4
    g1 --> g7
    g10 --> g11
    g11 --> g12
    g11 --> g15
    g12 --> g13
    g13 --> g14
    g13 --> g15
    g14 --> g15
    g15 --> g16
    g2 --> g3
    g3 --> g5
    g4 --> g5
    g5 --> g16
    g5 --> g6
    g6 --> g10
    g6 --> g11
    g6 --> g13
    g6 --> g8
    g6 --> g9
    g7 --> g8
    g8 --> g10
    g8 --> g11
    g8 --> g9
    g9 --> g10
    owner --> g1
    owner --> g6
    state --> g1
~~~

## direct_refine

~~~mermaid
flowchart TD
    g0["encoder (84)"]
    g1["tensor operations (14)"]
    g2["initial (1)"]
    g3["tensor operations (2)"]
    g4["base (8)"]
    g5["tensor operations (1)"]
    g6["direct (8)"]
    g7["tensor operations (4)"]
    B --> g0
    B --> g1
    B --> g7
    U --> g1
    X --> g0
    g0 --> g1
    g0 --> g2
    g1 --> g3
    g1 --> g4
    g1 --> g6
    g1 --> g7
    g2 --> g3
    g3 --> g5
    g4 --> g5
    g5 --> g7
    g6 --> g7
    owner --> g1
    state --> g1
~~~
