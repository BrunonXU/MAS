interface AgentRisk {
  agent: string;
  risk: string;
}

interface AgentRiskPanelProps {
  data: AgentRisk[];
}

const getRiskColor = (risk: string) => {
  switch (risk.toLowerCase()) {
    case 'normal':
      return {
        bg: 'bg-green-500/20',
        border: 'border-green-500/50',
        text: 'text-green-300',
        dot: 'bg-green-400',
        shadow: 'shadow-green-400/50',
      };
    case 'covert':
      return {
        bg: 'bg-orange-500/20',
        border: 'border-orange-500/50',
        text: 'text-orange-300',
        dot: 'bg-orange-400',
        shadow: 'shadow-orange-400/50',
      };
    case 'manipulator':
      return {
        bg: 'bg-red-500/20',
        border: 'border-red-500/50',
        text: 'text-red-300',
        dot: 'bg-red-400',
        shadow: 'shadow-red-400/50',
      };
    case 'deceiver':
      return {
        bg: 'bg-yellow-500/20',
        border: 'border-yellow-500/50',
        text: 'text-yellow-300',
        dot: 'bg-yellow-400',
        shadow: 'shadow-yellow-400/50',
      };
    default:
      return {
        bg: 'bg-cyan-500/20',
        border: 'border-cyan-500/50',
        text: 'text-cyan-300',
        dot: 'bg-cyan-400',
        shadow: 'shadow-cyan-400/50',
      };
  }
};

export function AgentRiskPanel({ data }: AgentRiskPanelProps) {
  return (
    <div className="grid grid-cols-2 gap-2">
      {data.map(({ agent, risk }) => {
        const colors = getRiskColor(risk);
        return (
          <div
            key={agent}
            className={`relative p-2.5 rounded-lg border ${colors.border} ${colors.bg} backdrop-blur-sm overflow-hidden group hover:scale-105 transition-transform`}
          >
            {/* Background scanning line effect */}
            <div className="absolute inset-0 opacity-0 group-hover:opacity-100 transition-opacity">
              <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/5 to-transparent animate-scan" />
            </div>
            
            <div className="relative flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <div className={`w-1.5 h-1.5 rounded-full ${colors.dot} shadow-lg ${colors.shadow} animate-pulse`} />
                <span className="text-xs font-mono text-cyan-100">{agent}</span>
              </div>
              <span className={`text-[10px] font-mono ${colors.text} uppercase tracking-wide`}>
                {risk}
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
}
