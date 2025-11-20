import { useEffect, useState } from 'react';
import { Progress } from './ui/progress';

interface BehaviorData {
  name: string;
  percentage: number;
  color: string;
}

interface BehaviorChartProps {
  data: BehaviorData[];
}

function useCountUp(target: number, duration: number = 1500) {
  const [count, setCount] = useState(0);

  useEffect(() => {
    let startTime: number;
    let animationFrame: number;

    const animate = (currentTime: number) => {
      if (!startTime) startTime = currentTime;
      const progress = Math.min((currentTime - startTime) / duration, 1);
      
      // Easing function for smooth animation
      const easeOutQuart = 1 - Math.pow(1 - progress, 4);
      setCount(Math.floor(easeOutQuart * target));

      if (progress < 1) {
        animationFrame = requestAnimationFrame(animate);
      } else {
        setCount(target);
      }
    };

    animationFrame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(animationFrame);
  }, [target, duration]);

  return count;
}

export function BehaviorChart({ data }: BehaviorChartProps) {
  return (
    <div className="space-y-3">
      {data.map((behavior, index) => {
        const animatedValue = useCountUp(behavior.percentage, 1500 + index * 200);
        
        return (
          <div key={behavior.name} className="space-y-1.5">
            <div className="flex justify-between items-center">
              <span className="text-xs text-cyan-100 font-mono">{behavior.name}</span>
              <span 
                className="text-xs px-1.5 py-0.5 bg-cyan-500/20 text-cyan-300 rounded font-mono border border-cyan-500/30 relative animate-pulse"
                style={{
                  textShadow: `0 0 10px ${behavior.color}80, 0 0 20px ${behavior.color}40`,
                  boxShadow: `0 0 15px ${behavior.color}30, inset 0 0 10px ${behavior.color}10`,
                  animationDuration: '2s',
                }}
              >
                <span className="relative z-10">{animatedValue}%</span>
                <div 
                  className="absolute inset-0 rounded animate-pulse"
                  style={{
                    background: `radial-gradient(circle at center, ${behavior.color}20 0%, transparent 70%)`,
                    animationDuration: '3s',
                  }}
                />
              </span>
            </div>
            <div className="relative h-3 bg-slate-800/50 rounded overflow-hidden border border-slate-700/50">
              <div
                className="absolute left-0 top-0 h-full transition-all duration-700 ease-out"
                style={{
                  width: `${behavior.percentage}%`,
                  background: `linear-gradient(90deg, ${behavior.color}88 0%, ${behavior.color} 100%)`,
                  boxShadow: `0 0 20px ${behavior.color}60`,
                }}
              />
              {/* Scanning line effect */}
              <div 
                className="absolute left-0 top-0 h-full w-1 animate-pulse"
                style={{
                  background: `linear-gradient(90deg, transparent, ${behavior.color} 50%, transparent)`,
                  animation: 'scan 2s ease-in-out infinite',
                  animationDelay: `${index * 0.3}s`,
                  filter: 'blur(2px)',
                  width: '30px',
                }}
              />
              <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/5 to-transparent" />
              {/* Grid overlay */}
              <div 
                className="absolute inset-0 opacity-20"
                style={{
                  backgroundImage: 'repeating-linear-gradient(90deg, transparent, transparent 10px, rgba(6, 182, 212, 0.1) 10px, rgba(6, 182, 212, 0.1) 11px)',
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
