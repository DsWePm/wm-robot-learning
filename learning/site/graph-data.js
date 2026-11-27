/** 保存两条当前路线的节点、连线、布局和说明文字，供架构交互页面读取。 */
export const frame = { width: 1120, height: 466, nodeHeight: 68 };
export const edgeColors = {
  neutral: "#6d7b86",
  visual: "#40678c",
  text: "#247365",
  prediction: "#695683",
  control: "#996227",
  feedback: "#276755",
};

const nodes = {
  obs: {
    title: "真实观测", meta: "相机与本体", tone: "visual",
    thumb: "/source/learning/site/figures/camera-sample.jpg",
    body: "缩略图来自任务 34 的真实仿真回放。画面进入视觉编码器，机械臂读数同时作为本体状态输入。",
    input: "仿真初始观测或执行反馈", output: "相机画面及末端、夹爪读数", topic: "execution",
  },
  vision: {
    title: "空间编码器", meta: "ResNet18 → PCA", tone: "visual", tokens: true,
    body: "每帧保留 4×4 个空间格子，每格压缩成 128 维。",
    input: "真实相机帧", output: "16 × 128 的视觉特征", topic: "w2",
  },
  state: {
    title: "机械臂状态", meta: "末端位置、姿态、两指", tone: "visual",
    body: "记录末端的三维位置、三维旋转表示和两指位置。",
    input: "仿真机器人读数", output: "8 维本体状态", topic: "execution",
  },
  prompt: {
    title: "任务指令", meta: "“把黑碗放到盘上”", tone: "text",
    body: "演示任务 34 的原始指令指定盘子和小烤盅之间的黑碗。训练窗口按任务取原句，执行时由任务输入提供指令。",
    input: "原始自然语言任务句子", output: "给冻结文本编码器的完整指令", topic: "route-3",
  },
  textTokens: {
    title: "文本编码器", meta: "冻结 MiniLM", tone: "text", tokens: true,
    body: "把原句变成一串每个词元 384 维的特征，同时保存有效词元掩码。联合生成每一步读取同一条任务条件。",
    input: "完整任务句子", output: "文字词元序列及有效位置掩码", topic: "route-3",
  },
  textVector: {
    title: "文本编码器", meta: "冻结 MiniLM → 句向量", tone: "text", tokens: true,
    body: "对原指令的有效词元求平均，得到一个 384 维任务向量。这个向量作为真实执行和预演时的直接策略条件。",
    input: "完整任务句子", output: "送给 RL 策略的 384 维指令向量", topic: "policy-loop",
  },
  sequence: {
    title: "真实观测序列", meta: "8 帧视觉 · 本体 · 已执行动作", tone: "visual", tokens: true,
    body: "最近 8 帧视觉与本体状态，加上已经执行的历史动作，作为模型判断下一目标的观测。",
    input: "真实视觉、本体历史与已执行动作", output: "共享 Transformer 读取的真实历史", topic: "route-3",
  },
  cross: {
    title: "交叉注意力", meta: "视觉与动作查询 · 文本键值", tone: "text",
    body: "Transformer 用当前序列作查询，用 MiniLM 词元作键和值。这个模块已经验证会随任务句子改变输出，并忽略补齐位置。",
    input: "模型序列、文字词元及有效掩码", output: "带有任务指令条件的序列", topic: "route-3",
  },
  joint: {
    title: "目标、步数与联合生成", meta: "共享 4 层 Transformer", tone: "prediction",
    body: "目标头先预测下一张目标画面，步数头结合目标估计剩余步数。联合 Flow Matching 以目标和计划步数为条件，把噪声逐次改成时间对齐的未来视觉和动作。",
    input: "真实历史、指令、模型预测的目标和步数", output: "时间对齐的未来视觉和动作", topic: "route-3",
  },
  visuals: {
    title: "未来视觉特征", meta: "单次最多 32 步", tone: "visual", tokens: true,
    body: "描述模型预期动作之后会出现的场景，和生成的动作按时间配对。",
    input: "联合生成模型的视觉输出", output: "与动作对应的未来视觉特征", topic: "route-3",
  },
  actions: {
    title: "未来动作块", meta: "每步 7 维 · 最多 32 步", tone: "control", tokens: true,
    body: "每执行最多 8 步，用实际相机和本体观测检查。发现走偏时取消未发出的动作，从最新观测重新计算。",
    input: "联合生成模型的动作输出", output: "末端增量和夹爪命令", topic: "route-3",
  },
  transformer: {
    title: "共享 Transformer", meta: "当前状态表示", tone: "prediction",
    body: "以真实或预测的观测形成当前表示。接到策略动作后，同一主干负责下一状态的预测。",
    input: "真实历史或上一轮预测", output: "给意图头的当前表示", topic: "policy-loop",
  },
  intent: {
    title: "意图头", meta: "给策略的本步条件", tone: "prediction",
    body: "把主干当前表示转换成下一步的条件。意图条件的具体表示待定。",
    input: "Transformer 的当前表示", output: "本步的意图条件", topic: "policy-loop",
  },
  policy: {
    title: "RL 策略", meta: "意图 + 全局指令", tone: "control",
    body: "直接读取 384 维的原始任务指令向量，以及共享主干生成的意图条件。真实执行与预演使用同一策略。",
    input: "意图条件、任务句向量", output: "连续的 7 维控制动作块，块长待定", topic: "policy-loop",
  },
  next: {
    title: "同一主干预测下一状态", meta: "用回填动作推进预演", tone: "prediction",
    body: "共享 Transformer 根据当前状态和策略动作预测下一状态，再读回同一主干。下一状态的具体表示待确认。",
    input: "当前状态与策略的动作", output: "下一步预演的状态", topic: "policy-loop",
  },
  robot: {
    title: "机械臂执行", meta: "LIBERO · 真实闭环", tone: "control",
    body: "仿真机械臂执行动作，返回新观测和任务反馈。",
    input: "7 维控制动作", output: "相机、机械臂状态和任务反馈", topic: "execution",
  },
};

/** 为指定架构节点附加布局坐标、宽度和计划状态。 */
function place(id, x, y, width, planned = false) {
  return { id, x, y, width, planned, ...nodes[id] };
}

/** 声明一条带颜色、标签和路径的架构连线。 */
function wire(from, to, d, { tone = "neutral", planned = false, label = "", x = 0, y = 0 } = {}) {
  return { from, to, d, tone, planned, label, x, y };
}

export const diagrams = {
  joint: {
    topic: "route-3",
    status: "路线一完整任务对照已完成，9,000次表现较好",
    note: "模型根据 8 帧实际历史和任务指令提出目标并估计步数，单次最多生成 32 步。执行最多 8 步后检查新观测，走偏就重算。",
    panels: [
      { x: 18, y: 54, width: 335, height: 339, title: "真实观测与任务指令", tone: "input" },
      { x: 381, y: 54, width: 341, height: 339, title: "联合生成 Transformer", tone: "model" },
      { x: 747, y: 54, width: 355, height: 339, title: "预测输出与真实执行", tone: "output" },
    ],
    nodes: [
      place("obs", 38, 84, 141), place("vision", 193, 84, 144),
      place("state", 193, 180, 144), place("prompt", 38, 293, 141), place("textTokens", 193, 293, 144),
      place("sequence", 422, 84, 258, true), place("cross", 422, 189, 258), place("joint", 422, 293, 258, true),
      place("visuals", 765, 114, 150, true), place("actions", 765, 293, 150, true), place("robot", 933, 293, 154),
    ],
    edges: [
      wire("obs", "vision", "M179 118H193", { tone: "visual" }),
      wire("obs", "state", "M109 152V214H193", { tone: "visual" }),
      wire("prompt", "textTokens", "M179 327H193", { tone: "text" }),
      wire("vision", "sequence", "M337 118H422", { tone: "visual", planned: true }),
      wire("state", "sequence", "M337 214H367V140H422", { tone: "visual", planned: true }),
      wire("textTokens", "cross", "M337 327H393V223H422", { tone: "text", label: "文本词元", x: 391, y: 280 }),
      wire("sequence", "cross", "M551 152V189", { tone: "visual", label: "视觉与动作", x: 610, y: 177 }),
      wire("cross", "joint", "M551 257V293", { tone: "prediction", planned: true }),
      wire("joint", "visuals", "M680 315H734V148H765", { tone: "visual", planned: true }),
      wire("joint", "actions", "M680 327H765", { tone: "control", planned: true }),
      wire("actions", "robot", "M915 327H933", { tone: "control", planned: true }),
      wire("robot", "obs", "M1010 361V435H28V118H38", { tone: "feedback", label: "执行后刷新真实观测", x: 573, y: 424 }),
    ],
    order: ["obs", "vision", "state", "prompt", "textTokens", "sequence", "cross", "joint", "visuals", "actions", "robot"],
  },
  loop: {
    topic: "policy-loop",
    status: "指令向量已就绪 · RL Policy 待接入",
    note: "真实执行和预演共用策略与任务指令。策略的动作回到共享主干后，继续预测下一状态。",
    panels: [
      { x: 18, y: 54, width: 335, height: 339, title: "真实观测与任务指令", tone: "input" },
      { x: 381, y: 54, width: 341, height: 339, title: "共享 Transformer 与意图", tone: "model" },
      { x: 747, y: 54, width: 355, height: 339, title: "策略与执行", tone: "output" },
    ],
    nodes: [
      place("prompt", 38, 84, 141), place("textVector", 193, 84, 144),
      place("obs", 38, 206, 141), place("vision", 193, 206, 144), place("state", 193, 293, 144),
      place("transformer", 411, 178, 136, true), place("intent", 569, 178, 137, true),
      place("policy", 765, 178, 150, true), place("robot", 933, 178, 154),
      place("next", 411, 293, 295, true),
    ],
    edges: [
      wire("prompt", "textVector", "M179 118H193", { tone: "text" }),
      wire("textVector", "policy", "M337 118H840V178", { tone: "text", planned: true, label: "同一个全局指令向量", x: 597, y: 107 }),
      wire("obs", "vision", "M179 240H193", { tone: "visual" }),
      wire("obs", "state", "M109 274V327H193", { tone: "visual" }),
      wire("vision", "transformer", "M337 240H367V212H411", { tone: "visual", planned: true }),
      wire("state", "transformer", "M337 327H391V230H411", { tone: "visual", planned: true }),
      wire("transformer", "intent", "M547 212H569", { tone: "prediction", planned: true }),
      wire("intent", "policy", "M706 212H765", { tone: "prediction", planned: true }),
      wire("policy", "robot", "M915 212H933", { tone: "control", planned: true }),
      wire("policy", "next", "M840 246V327H706", { tone: "prediction", planned: true, label: "预演时回填动作", x: 773, y: 316 }),
      wire("next", "transformer", "M471 293V246", { tone: "prediction", planned: true, label: "回填状态", x: 516, y: 276 }),
      wire("robot", "obs", "M1010 246V435H28V240H38", { tone: "feedback", label: "机械臂返回真实观测", x: 572, y: 424 }),
    ],
    order: ["prompt", "textVector", "obs", "vision", "state", "transformer", "intent", "policy", "next", "robot"],
  },
};
