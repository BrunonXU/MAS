import { useEffect, useRef } from 'react';

interface Node {
  x: number;
  y: number;
  label?: string;
}

interface Line {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

interface Particle {
  progress: number;
  speed: number;
  lineIndex: number;
}

interface TopologyCanvasProps {
  type: string;
  inputText: string;
}

export function TopologyCanvas({ type, inputText }: TopologyCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animationFrameRef = useRef<number>();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let lines: Line[] = [];
    let nodes: Node[] = [];
    let particles: Particle[] = [];

    const drawNode = (x: number, y: number, label?: string) => {
      // Outer glow
      ctx.shadowColor = '#06b6d4';
      ctx.shadowBlur = 15;
      
      // Node fill
      const gradient = ctx.createRadialGradient(x, y, 0, x, y, 20);
      gradient.addColorStop(0, '#0ea5e9');
      gradient.addColorStop(1, '#0c4a6e');
      ctx.fillStyle = gradient;
      
      ctx.beginPath();
      ctx.arc(x, y, 20, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#06b6d4';
      ctx.lineWidth = 2;
      ctx.stroke();
      
      ctx.shadowBlur = 0;

      if (label) {
        ctx.fillStyle = '#e0f2fe';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, x, y);
      }
    };

    const drawLine = (x1: number, y1: number, x2: number, y2: number) => {
      ctx.strokeStyle = '#06b6d4';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };

    const drawParticle = (line: Line, progress: number) => {
      const x = line.x1 + (line.x2 - line.x1) * progress;
      const y = line.y1 + (line.y2 - line.y1) * progress;
      
      // Glow effect
      ctx.shadowColor = '#22d3ee';
      ctx.shadowBlur = 20;
      
      // Draw particle
      const gradient = ctx.createRadialGradient(x, y, 0, x, y, 5);
      gradient.addColorStop(0, '#22d3ee');
      gradient.addColorStop(0.5, '#06b6d4');
      gradient.addColorStop(1, 'transparent');
      ctx.fillStyle = gradient;
      
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
      
      ctx.shadowBlur = 0;
    };

    // Setup topology based on type
    if (type === 'type1') {
      // Chain topology (链型)
      nodes = [
        { x: 60, y: 80 },
        { x: 160, y: 80 },
        { x: 260, y: 80 },
        { x: 260, y: 180 },
        { x: 160, y: 180 },
        { x: 60, y: 180 },
      ];

      lines = [];
      for (let i = 0; i < nodes.length - 1; i++) {
        lines.push({
          x1: nodes[i].x,
          y1: nodes[i].y,
          x2: nodes[i + 1].x,
          y2: nodes[i + 1].y,
        });
      }
    } else if (type === 'type2') {
      // Fully connected topology (全连接) - Complete graph with 5 nodes
      const centerX = 160;
      const centerY = 130;
      const radius = 80;
      
      // Create 5 nodes in a pentagon shape
      nodes = [];
      for (let i = 0; i < 5; i++) {
        const angle = (i * 2 * Math.PI / 5) - Math.PI / 2; // Start from top
        nodes.push({
          x: centerX + radius * Math.cos(angle),
          y: centerY + radius * Math.sin(angle),
          label: String(i + 1),
        });
      }

      // Connect every node to every other node
      lines = [];
      for (let i = 0; i < nodes.length; i++) {
        for (let j = i + 1; j < nodes.length; j++) {
          lines.push({
            x1: nodes[i].x,
            y1: nodes[i].y,
            x2: nodes[j].x,
            y2: nodes[j].y,
          });
        }
      }
    } else if (type === 'type3') {
      // Star topology (星型)
      const centerNode: Node = { x: 160, y: 130, label: 'Aa' };
      const outerNodes: Node[] = [
        { x: 160, y: 50 },
        { x: 260, y: 100 },
        { x: 260, y: 160 },
        { x: 160, y: 210 },
        { x: 60, y: 130 },
      ];

      nodes = [centerNode, ...outerNodes];
      lines = [];
      
      outerNodes.forEach((node) => {
        lines.push({
          x1: centerNode.x,
          y1: centerNode.y,
          x2: node.x,
          y2: node.y,
        });
      });
    }

    // Create particles for each line
    particles = [];
    lines.forEach((_, index) => {
      // Create 2-3 particles per line
      const numParticles = Math.floor(Math.random() * 2) + 2;
      for (let i = 0; i < numParticles; i++) {
        particles.push({
          progress: Math.random(),
          speed: 0.003 + Math.random() * 0.005,
          lineIndex: index,
        });
      }
    });

    // Animation loop
    const animate = () => {
      // Clear canvas
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Draw all lines
      lines.forEach((line) => {
        drawLine(line.x1, line.y1, line.x2, line.y2);
      });

      // Update and draw particles
      particles.forEach((particle) => {
        particle.progress += particle.speed;
        if (particle.progress > 1) {
          particle.progress = 0;
        }
        
        const line = lines[particle.lineIndex];
        if (line) {
          drawParticle(line, particle.progress);
        }
      });

      // Draw all nodes on top
      nodes.forEach((node) => drawNode(node.x, node.y, node.label));

      animationFrameRef.current = requestAnimationFrame(animate);
    };

    animate();

    return () => {
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
    };
  }, [type, inputText]);

  return (
    <div className="relative">
      <canvas
        ref={canvasRef}
        width={320}
        height={260}
        className="border border-cyan-500/30 rounded-lg bg-slate-900/50 backdrop-blur shadow-lg shadow-cyan-500/20"
      />
      {/* Corner decorations */}
      <div className="absolute top-0 left-0 w-2 h-2 border-t-2 border-l-2 border-cyan-400" />
      <div className="absolute top-0 right-0 w-2 h-2 border-t-2 border-r-2 border-cyan-400" />
      <div className="absolute bottom-0 left-0 w-2 h-2 border-b-2 border-l-2 border-cyan-400" />
      <div className="absolute bottom-0 right-0 w-2 h-2 border-b-2 border-r-2 border-cyan-400" />
    </div>
  );
}