interface StatusIndicatorProps {
  label: string;
  value: string;
  status?: 'active' | 'idle' | 'processing';
}

export function StatusIndicator({ label, value, status = 'active' }: StatusIndicatorProps) {
  const statusColors = {
    active: 'bg-green-500',
    idle: 'bg-gray-500',
    processing: 'bg-yellow-500',
  };

  return (
    <div className="flex items-center gap-2 text-xs">
      <div className="relative">
        <div className={`w-2 h-2 rounded-full ${statusColors[status]}`} />
        {status === 'active' && (
          <div className={`absolute inset-0 w-2 h-2 rounded-full ${statusColors[status]} animate-ping`} />
        )}
      </div>
      <span className="text-gray-400">{label}:</span>
      <span className="text-cyan-400 font-mono">{value}</span>
    </div>
  );
}
