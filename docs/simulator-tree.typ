#set page(
  paper: "a4",
  flipped: true,
  margin: (top: 10mm, bottom: 9mm, left: 10mm, right: 10mm),
  footer: context [
    #set text(size: 8pt, fill: rgb("#64748b"), font: ("Hiragino Sans GB", "Heiti SC"))
    #grid(
      columns: (1fr, auto),
      [Chamber 调研 · 具身与 3D/4D 仿真器 → Benchmark 演进树（2026 年 12 月）],
      [第 #counter(page).display() / #counter(page).final().first() 页],
    )
  ],
)
#set text(font: ("Hiragino Sans GB", "Heiti SC", "Helvetica Neue"), fill: rgb("#0f172a"))

#grid(
  columns: (1fr, auto),
  align: horizon,
  [
    #text(size: 13.5pt, weight: "bold")[图 1 · 具身操作与导航：仿真器 → Benchmark 演进树]
    #linebreak()
    #text(size: 8.5pt, fill: rgb("#64748b"))[按「2025–26 新型 / 当前主力 / 传统老牌」分层，右端标注发布年份与 Chamber 接入状态]
  ],
  [
    #set text(size: 8pt, weight: "bold")
    #box(fill: rgb("#7c3aed"), radius: 3pt, inset: (x: 5pt, y: 2pt), text(fill: white)[2025–26 新型])
    #h(3pt)
    #box(fill: rgb("#0f766e"), radius: 3pt, inset: (x: 5pt, y: 2pt), text(fill: white)[当前主力 / 已接])
    #h(3pt)
    #box(fill: rgb("#64748b"), radius: 3pt, inset: (x: 5pt, y: 2pt), text(fill: white)[经典老牌])
  ],
)
#v(4pt)
#align(center, image("tree_embodied.svg", width: 100%))

#pagebreak()

#grid(
  columns: (1fr, auto),
  align: horizon,
  [
    #text(size: 13.5pt, weight: "bold")[图 2 · 3D / 4D 物理编程：引擎 → Benchmark 演进树]
    #linebreak()
    #text(size: 8.5pt, fill: rgb("#64748b"))[覆盖 Blender / Taichi / CAD 主力与 2026 年底 Rattle (Bob) / Rust (Sculta) 超轻新引擎]
  ],
  [
    #set text(size: 8pt, weight: "bold")
    #box(fill: rgb("#7c3aed"), radius: 3pt, inset: (x: 5pt, y: 2pt), text(fill: white)[2026 极新引擎])
    #h(3pt)
    #box(fill: rgb("#0f766e"), radius: 3pt, inset: (x: 5pt, y: 2pt), text(fill: white)[主力 / 已接])
    #h(3pt)
    #box(fill: rgb("#1d4ed8"), radius: 3pt, inset: (x: 5pt, y: 2pt), text(fill: white)[工程 CAD])
  ],
)
#v(8pt)
#align(center, image("tree_3d4d.svg", width: 100%))
#v(8pt)
#block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.6pt + rgb("#e2e8f0"),
  radius: 5pt,
  inset: (x: 10pt, y: 7pt),
  text(size: 8.5pt, fill: rgb("#475569"))[
    *注（Rattle 生态核实）*：社区已用 Anthropic Rattle（2026-12）写出超轻 3D 引擎 *Bob*（1.03 MB），同期还有纯 Rust + MCP 的 *Sculta*；目前 *尚无* 基于 Rattle 的具身物理仿真器，具身新星仍以 GPU 并行的 *Genesis / MuJoCo Warp / Newton* 及 Rust 引擎 *MotrixSim* 为主。
  ],
)
