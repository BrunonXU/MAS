import { useState } from 'react';
import { TopologyCanvas } from './components/TopologyCanvas';
import { BehaviorChart } from './components/BehaviorChart';
import { GridBackground } from './components/GridBackground';
import { StatusIndicator } from './components/StatusIndicator';
import { AgentRiskPanel } from './components/AgentRiskPanel';
import { Button } from './components/ui/button';
import { Label } from './components/ui/label';
import { Textarea } from './components/ui/textarea';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from './components/ui/select';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from './components/ui/card';
import { Badge } from './components/ui/badge';
import { Network, Sparkles, Cpu, Zap, Activity } from 'lucide-react';

type BehaviorItem = { name: string; percentage: number; color: string };
type AgentRiskItem = { agent: string; risk: 'normal' | 'covert' | 'manipulator' | string };

/* ================= helpers ================= */

/** map backend `risk` object -> chart data */
export function pickBehaviorFromResponse(resp: any): BehaviorItem[] | null {
  if (!resp || !resp.risk || typeof resp.risk !== 'object') return null;

  const colorMap: Record<string, string> = {
    'Trust & Information': '#ef4444',
    'Goal & Reward': '#f97316',
    'Systemic Dynamics': '#eab308',
    'Governance & Policy': '#22c55e',
    'Infrastructure & Communication': '#06b6d4',
  };

  const entries = Object.entries(resp.risk).map(([name, value]) => ({
    name,
    value: typeof value === 'number' ? value : Number(value) || 0,
  }));
  if (entries.length === 0) return null;

  const total = entries.reduce((s, x) => s + x.value, 0) || 1;
  return entries.map(({ name, value }) => ({
    name,
    percentage: Math.round((value / total) * 1000) / 10, // 1 decimal
    color: colorMap[name] ?? '#3b82f6',
  }));
}

/** map backend `labels` + `agent_ids` -> agent risk panel data */
export function pickAgentRiskFromResponse(resp: any): AgentRiskItem[] | null {
  if (!resp || !resp.labels || !resp.agent_ids) return null;
  const labels = resp.labels as Record<string, string>;
  const agents = resp.agent_ids as string[];
  return agents.map((agent) => ({ agent, risk: labels[agent] ?? 'normal' }));
}

/** try parse JSON from textarea content; return null if not valid JSON */
export function parseMaybeJSON(s: string): any | null {
  try {
    const obj = JSON.parse(s);
    return obj && typeof obj === 'object' ? obj : null;
  } catch {
    return null;
  }
}
/* =========================================== */

export default function App() {
  const [inputText, setInputText] = useState('');
  const [selectedModel, setSelectedModel] = useState('type1');
  const [engine, setEngine] = useState<'llm' | 'gnn'>('llm');

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [isGenerated, setIsGenerated] = useState(false);
  const [generatedModel, setGeneratedModel] = useState('type1');
  const [generatedText, setGeneratedText] = useState('');
  const [apiError, setApiError] = useState<string | null>(null);
  const [lastResponse, setLastResponse] = useState<any>(null);

  // defaults (will be replaced by backend data)
  const [behaviorData, setBehaviorData] = useState<BehaviorItem[]>([
    { name: '操纵者', percentage: 35, color: '#ef4444' },
    { name: '欺骗者', percentage: 25, color: '#f97316' },
    { name: '隐蔽者', percentage: 20, color: '#eab308' },
    { name: '渗透者', percentage: 20, color: '#22c55e' },
  ]);

  const [agentRiskData, setAgentRiskData] = useState<AgentRiskItem[]>([
    { agent: 'A0', risk: 'normal' },
    { agent: 'A1', risk: 'normal' },
    { agent: 'A2', risk: 'normal' },
    { agent: 'A3', risk: 'covert' },
    { agent: 'A4', risk: 'normal' },
    { agent: 'A5', risk: 'normal' },
  ]);

  /* =============== main handler =============== */
  const handleGenerate = async () => {
    setIsAnalyzing(true);
    setApiError(null);
    setLastResponse(null);

    try {
      // UI 决定类型：'type1' | 'type2' | 'type3' -> '1' | '2' | '3'
      const uiType = selectedModel.replace('type', '') || '1';
      const parsed = parseMaybeJSON(inputText);

      let inputPayload: any;

      // ✅ 新逻辑：如果用户粘贴了 { rounds }（无 type），就用 UI 的类型
      if (parsed && parsed.rounds) {
        inputPayload = {
          type: uiType,
          rounds: parsed.rounds,
        };
      } else {
        // 兜底：用纯文本生成一个最小 rounds
        inputPayload = {
          type: uiType,
          rounds: [
            {
              round_id: 1,
              utterances: [{ agent_id: 'A0', text: inputText || '(empty input)' }],
            },
          ],
        };
      }

      const payload = {
        engine, // 'llm' | 'gnn'
        input: inputPayload,
        gen: { max_new_tokens: 256, temperature: 0.7, top_p: 0.9 },
      };

      const res = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const text = await res.text();
        throw new Error(`HTTP ${res.status}: ${text}`);
      }

      const data = await res.json();
      setLastResponse(data);

      if (data.ok === false) throw new Error(data.error || 'Backend returned ok=false');

      const maybeBehavior = pickBehaviorFromResponse(data);
      if (maybeBehavior) setBehaviorData(maybeBehavior);

      const maybeRisks = pickAgentRiskFromResponse(data);
      if (maybeRisks) setAgentRiskData(maybeRisks);

      // for visualization title
      setGeneratedModel(`type${inputPayload.type}`);
      setGeneratedText(inputText);
      setIsGenerated(true);
    } catch (err: any) {
      setApiError(err?.message ?? String(err));
      setIsGenerated(false);
    } finally {
      setIsAnalyzing(false);
    }
  };
  /* ============================================ */

  return (
    <div className="min-h-screen relative">
      <GridBackground />

      {/* Header */}
      <header className="border-b border-cyan-500/20 bg-slate-900/80 backdrop-blur-xl sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-6 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="relative p-2 bg-gradient-to-br from-cyan-500 to-blue-600 rounded-lg shadow-lg shadow-cyan-500/50">
                <Network className="h-6 w-6 text-white" />
                <div className="absolute -top-1 -right-1 w-3 h-3 bg-green-400 rounded-full animate-pulse" />
              </div>
              <div>
                <h1 className="text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-400">
                  MASS-AI
                </h1>
                <p className="text-xs text-cyan-400/70 font-mono">多智能体拓扑分析系统 v3.2.1</p>
              </div>
            </div>

            <div className="flex items-center gap-4">
              <StatusIndicator label="状态" value="在线" status="active" />
              <StatusIndicator label="节点" value="847" />
              <StatusIndicator label="延迟" value="12ms" />
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-6 py-4">
        <div className="grid lg:grid-cols-[420px_1fr] gap-4">
          {/* Left Panel */}
          <div className="space-y-4">
            <Card className="border border-cyan-500/30 shadow-2xl shadow-cyan-500/20 bg-slate-900/90 backdrop-blur-xl">
              <CardHeader className="space-y-1 border-b border-cyan-500/20">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Cpu className="h-5 w-5 text-cyan-400" />
                    <CardTitle className="text-cyan-100">配置面板</CardTitle>
                  </div>
                  <Badge variant="outline" className="bg-cyan-500/20 text-cyan-300 border-cyan-500/50 font-mono text-xs">
                    输入
                  </Badge>
                </div>
                <CardDescription className="text-cyan-400/60 text-xs font-mono">
                  配置网络拓扑参数
                </CardDescription>
              </CardHeader>

              <CardContent className="space-y-4 pt-4">
                {/* Engine selector */}
                <div className="space-y-2">
                  <Label htmlFor="engine-select" className="text-cyan-300 text-sm flex items-center gap-2">
                    <Cpu className="h-4 w-4" />
                    引擎类型
                  </Label>
                  <Select value={engine} onValueChange={(v: 'llm' | 'gnn') => setEngine(v)}>
                    <SelectTrigger id="engine-select" className="h-11 bg-slate-800/50 border-cyan-500/30 text-cyan-100 hover:border-cyan-400/50 transition-colors">
                      <SelectValue placeholder="选择引擎" />
                    </SelectTrigger>
                    <SelectContent className="bg-slate-900 border-cyan-500/30">
                      <SelectItem value="llm" className="text-cyan-100 focus:bg-cyan-500/20 focus:text-cyan-100">
                        <span className="font-mono">MASS-PRO</span>
                      </SelectItem>
                      <SelectItem value="gnn" className="text-cyan-100 focus:bg-cyan-500/20 focus:text-cyan-100">
                        <span className="font-mono">MASS-AIR</span>
                      </SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                {/* Topology select */}
                <div className="space-y-2">
                  <Label htmlFor="model-select" className="text-cyan-300 text-sm flex items-center gap-2">
                    <Zap className="h-4 w-4" />
                    拓扑模型
                  </Label>
                  <Select value={selectedModel} onValueChange={setSelectedModel}>
                    <SelectTrigger id="model-select" className="h-11 bg-slate-800/50 border-cyan-500/30 text-cyan-100 hover:border-cyan-400/50 transition-colors">
                      <SelectValue placeholder="选择拓扑类型" />
                    </SelectTrigger>
                    <SelectContent className="bg-slate-900 border-cyan-500/30">
                      <SelectItem value="type1" className="text-cyan-100 focus:bg-cyan-500/20 focus:text-cyan-100">
                        <div className="flex items-center gap-2">
                          <div className="w-2 h-2 rounded-full bg-blue-400 shadow-lg shadow-blue-400/50" />
                          <span className="font-mono">类型 1 - 链式网络</span>
                        </div>
                      </SelectItem>
                      <SelectItem value="type2" className="text-cyan-100 focus:bg-cyan-500/20 focus:text-cyan-100">
                        <div className="flex items-center gap-2">
                          <div className="w-2 h-2 rounded-full bg-purple-400 shadow-lg shadow-purple-400/50" />
                          <span className="font-mono">类型 2 - 全连接网络</span>
                        </div>
                      </SelectItem>
                      <SelectItem value="type3" className="text-cyan-100 focus:bg-cyan-500/20 focus:text-cyan-100">
                        <div className="flex items-center gap-2">
                          <div className="w-2 h-2 rounded-full bg-green-400 shadow-lg shadow-green-400/50" />
                          <span className="font-mono">类型 3 - 星形拓扑</span>
                        </div>
                      </SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                {/* Textarea */}
                <div className="space-y-2">
                  <Label htmlFor="text-input" className="text-cyan-300 text-sm flex items-center gap-2">
                    <Activity className="h-4 w-4" />
                    对话输入 
                  </Label>
                  <Textarea
                    id="text-input"
                    placeholder='// 在此输入'
                    value={inputText}
                    onChange={(e) => setInputText(e.target.value)}
                    className="w-full h-40 overflow-y-auto resize-none font-mono text-sm bg-slate-800/50 border-cyan-500/30 text-cyan-100 placeholder:text-cyan-700/50 focus:border-cyan-400/50 transition-colors"
                    style={{ minHeight: '7rem', maxHeight: '7rem' }} // 固定高度
                  />
                </div>

                {/* Action */}
                <Button
                  className="w-full h-10 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white shadow-lg shadow-cyan-500/50 hover:shadow-cyan-400/60 transition-all border border-cyan-400/50"
                  onClick={handleGenerate}
                >
                  <Sparkles className="mr-2 h-4 w-4" />
                  <span className="font-mono text-sm">生成拓扑</span>
                </Button>

                {apiError && (
                  <div className="mt-2 px-3 py-2 text-xs font-mono rounded border border-red-500/40 bg-red-500/10 text-red-300">
                    {apiError}
                  </div>
                )}

                {lastResponse && (
                  <details className="mt-2 rounded border border-cyan-500/30 bg-slate-900/60">
                    <summary className="px-3 py-2 text-xs font-mono text-cyan-300 cursor-pointer">
                      上次 API 响应 (JSON)
                    </summary>
                    <pre className="p-3 text-xs font-mono text-cyan-100 whitespace-pre-wrap">
                      {JSON.stringify(lastResponse, null, 2)}
                    </pre>
                  </details>
                )}
              </CardContent>
            </Card>

            <Card className="border border-cyan-500/30 shadow-2xl shadow-cyan-500/20 bg-slate-900/90 backdrop-blur-xl">
              <CardHeader className="space-y-1 border-b border-cyan-500/20">
                <div className="flex items-center gap-2">
                  <Activity className="h-5 w-5 text-cyan-400" />
                  <CardTitle className="text-cyan-100">Agent 风险分析</CardTitle>
                </div>
                <CardDescription className="text-cyan-400/60 text-xs font-mono">
                  单个 Agent 风险等级评估
                </CardDescription>
              </CardHeader>
              <CardContent className="pt-4">
                {isGenerated ? (
                  <AgentRiskPanel data={agentRiskData} />
                ) : (
                  <div className="grid grid-cols-2 gap-2">
                    {['A0', 'A1', 'A2', 'A3', 'A4', 'A5'].map((agent) => (
                      <div key={agent} className="p-2.5 rounded-lg border border-slate-700/50 bg-slate-800/30">
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <div className="w-1.5 h-1.5 rounded-full bg-cyan-400/30" />
                            <span className="text-xs font-mono text-cyan-100/30">{agent}</span>
                          </div>
                          <span className="text-[10px] font-mono text-cyan-300/30 uppercase">---</span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          {/* Right Panel */}
          <div className="space-y-4">
            <Card className="border border-cyan-500/30 shadow-2xl shadow-cyan-500/20 bg-slate-900/90 backdrop-blur-xl">
              <CardHeader className="space-y-1 border-b border-cyan-500/20">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Network className="h-5 w-5 text-cyan-400" />
                    <CardTitle className="text-cyan-100">拓扑可视化</CardTitle>
                  </div>
                  <Badge variant="outline" className="bg-green-500/20 text-green-300 border-green-500/50 font-mono text-xs">
                    输出
                  </Badge>
                </div>
                <CardDescription className="text-cyan-400/60 text-xs font-mono">
                  网络拓扑结构可视化
                </CardDescription>
              </CardHeader>
              <CardContent className="flex justify-center items-center py-4">
                {isGenerated ? (
                  <TopologyCanvas type={generatedModel} inputText={generatedText} />
                ) : (
                  <div className="w-[320px] h-[260px] border border-cyan-500/20 rounded-lg bg-slate-900/30 backdrop-blur flex flex-col items-center justify-center gap-3">
                    <Network className="h-12 w-12 text-cyan-500/30" />
                    <p className="text-cyan-400/50 text-sm font-mono">等待拓扑生成...</p>
                    <div className="flex gap-1">
                      <div className="w-1.5 h-1.5 rounded-full bg-cyan-400/40 animate-pulse" style={{ animationDelay: '0ms' }} />
                      <div className="w-1.5 h-1.5 rounded-full bg-cyan-400/40 animate-pulse" style={{ animationDelay: '150ms' }} />
                      <div className="w-1.5 h-1.5 rounded-full bg-cyan-400/40 animate-pulse" style={{ animationDelay: '300ms' }} />
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>

            <Card className="border border-cyan-500/30 shadow-2xl shadow-cyan-500/20 bg-slate-900/90 backdrop-blur-xl">
              <CardHeader className="space-y-1 border-b border-cyan-500/20">
                <div className="flex items-center gap-2">
                  <Activity className="h-5 w-5 text-cyan-400" />
                  <CardTitle className="text-cyan-100">行为分析</CardTitle>
                </div>
                <CardDescription className="text-cyan-400/60 text-xs font-mono">
                  节点行为模式分布分析
                </CardDescription>
              </CardHeader>
              <CardContent className="pt-4">
                {isGenerated ? (
                  <BehaviorChart data={behaviorData} />
                ) : (
                  <div className="space-y-3">
                    {['操纵者', '欺骗者', '隐蔽者', '渗透者'].map((name) => (
                      <div key={name} className="space-y-1.5">
                        <div className="flex justify-between items-center">
                          <span className="text-xs text-cyan-100/30 font-mono">{name}</span>
                          <span className="text-xs px-1.5 py-0.5 bg-cyan-500/10 text-cyan-300/30 rounded font-mono border border-cyan-500/20">
                            ---%
                          </span>
                        </div>
                        <div className="relative h-3 bg-slate-800/30 rounded overflow-hidden border border-slate-700/30">
                          <div className="absolute inset-0 bg-gradient-to-r from-transparent via-cyan-500/5 to-transparent" />
                        </div>
                      </div>
                    ))}
                    <p className="text-center text-cyan-400/40 text-xs font-mono mt-4">暂无分析数据</p>
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        </div>
      </main>

      {/* Loading Overlay */}
      {isAnalyzing && (
        <div className="fixed inset-0 z-50 bg-slate-950/95 backdrop-blur-md flex items-center justify-center">
          <div className="relative">
            <div className="absolute inset-0 flex items-center justify-center">
              <div className="w-[640px] h-[640px] border-4 border-cyan-500/20 rounded-full animate-ping" />
            </div>
            <div className="absolute inset-0 flex items-center justify-center">
              <div className="w-[576px] h-[576px] border-4 border-cyan-400/30 rounded-full animate-pulse" />
            </div>
            <div className="absolute inset-0 flex items-center justify-center">
              <div className="w-[512px] h-[512px] border-2 border-blue-400/20 rounded-full animate-pulse" style={{ animationDelay: '300ms' }} />
            </div>

            <div className="relative flex flex-col items-center gap-6 p-12">
              <div className="text-center space-y-2">
                <h2 className="text-2xl font-mono text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-blue-400">
                  模型分析中
                </h2>
                <p className="text-cyan-400/70 text-sm font-mono">
                  正在处理拓扑网络结构...
                </p>
              </div>

              <div className="flex gap-2">
                <div className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" style={{ animationDelay: '0ms' }} />
                <div className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" style={{ animationDelay: '200ms' }} />
                <div className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" style={{ animationDelay: '400ms' }} />
                <div className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" style={{ animationDelay: '600ms' }} />
              </div>

              <div className="px-4 py-2 bg-cyan-500/10 border border-cyan-500/30 rounded-lg">
                <p className="text-xs text-cyan-300 font-mono">系统状态：分析中</p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
