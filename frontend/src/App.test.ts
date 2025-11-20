import { describe, expect, it } from 'vitest';
import {
  parseMaybeJSON,
  pickAgentRiskFromResponse,
  pickBehaviorFromResponse,
} from './App';

describe('pickBehaviorFromResponse', () => {
  it('returns null when the payload is missing or malformed', () => {
    expect(pickBehaviorFromResponse(null)).toBeNull();
    expect(pickBehaviorFromResponse({})).toBeNull();
  });

  it('normalizes values and maps colors deterministically', () => {
    const payload = {
      risk: {
        'Trust & Information': 2,
        'Goal & Reward': 1,
        'Unknown Vector': 1,
      },
    };

    const result = pickBehaviorFromResponse(payload);
    expect(result).not.toBeNull();
    expect(result).toHaveLength(3);
    expect(result?.[0]).toMatchObject({ name: 'Trust & Information', percentage: 50, color: '#ef4444' });
    expect(result?.[1]).toMatchObject({ name: 'Goal & Reward', percentage: 25, color: '#f97316' });

    const fallbackColor = result?.find((item) => item.name === 'Unknown Vector')?.color;
    expect(fallbackColor).toBe('#3b82f6');
  });
});

describe('pickAgentRiskFromResponse', () => {
  it('maps agent ids to label values', () => {
    const payload = {
      labels: { A0: 'covert', A1: 'manipulator' },
      agent_ids: ['A0', 'A2'],
    };
    expect(pickAgentRiskFromResponse(payload)).toEqual([
      { agent: 'A0', risk: 'covert' },
      { agent: 'A2', risk: 'normal' },
    ]);
  });

  it('returns null when required fields are missing', () => {
    expect(pickAgentRiskFromResponse({})).toBeNull();
  });
});

describe('parseMaybeJSON', () => {
  it('returns parsed objects', () => {
    const obj = { rounds: [{ round_id: 1 }] };
    expect(parseMaybeJSON(JSON.stringify(obj))).toEqual(obj);
  });

  it('returns null for invalid JSON input', () => {
    expect(parseMaybeJSON('not json')).toBeNull();
    expect(parseMaybeJSON('"string literal"')).toBeNull();
  });
});
