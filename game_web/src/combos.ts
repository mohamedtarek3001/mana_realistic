import type { SpellKind } from './hand/gestures.ts';

/**
 * Spell combos: cast one spell, then a second within the window, and the pair
 * unleashes an extra effect on top of both spells. Works the same from hand
 * gestures, keys and mouse.
 */
export type ComboId = 'firestorm' | 'thunderfall' | 'supernova' | 'shockwave' | 'stormblade' | 'trislash';

export interface ComboDef {
  id: ComboId;
  name: string;
  first: SpellKind;
  then: SpellKind;
  /** Seconds after the first spell that the second still counts. */
  window: number;
  colour: string;
  /** What it does, for the spell list. */
  how: string;
}

export const COMBOS: ComboDef[] = [
  { id: 'firestorm', name: 'Firestorm', first: 'fireball', then: 'push', window: 1.6, colour: '#ff8a3d', how: 'the push fans four more fireballs out' },
  { id: 'thunderfall', name: 'Thunderfall', first: 'bolt', then: 'meteor', window: 1.8, colour: '#8fd8ff', how: 'two more meteors fall around the target, each struck by lightning' },
  { id: 'supernova', name: 'Supernova', first: 'zenith', then: 'blackhole', window: 3.2, colour: '#ffd36a', how: 'the sun collapses into a chain of arcane novas' },
  { id: 'shockwave', name: 'Shockwave', first: 'meteor', then: 'push', window: 2.0, colour: '#d39bff', how: 'an arcane nova bursts out from you' },
  { id: 'stormblade', name: 'Storm Blade', first: 'cleave', then: 'bolt', window: 1.4, colour: '#7fe2ff', how: 'three more bolts strike along the view' },
  { id: 'trislash', name: 'Tri-Slash', first: 'push', then: 'cleave', window: 1.4, colour: '#9fe7ff', how: 'two more blades cut at angles to yours' },
];

export class ComboTracker {
  private last: { spell: SpellKind; t: number } | null = null;

  /** Note a cast at time `t` (seconds); returns the combo it completes, if any. */
  register(spell: SpellKind, t: number): ComboDef | null {
    const prev = this.last;
    const hit = prev ? COMBOS.find((c) => c.first === prev.spell && c.then === spell && t - prev.t <= c.window) ?? null : null;
    // A finished combo does not start another one.
    this.last = hit ? null : { spell, t };
    return hit;
  }

  /** Combos the last spell has started and that are still open, with seconds left. */
  open(t: number): { combo: ComboDef; left: number }[] {
    const prev = this.last;
    if (!prev) return [];
    return COMBOS.filter((c) => c.first === prev.spell && t - prev.t <= c.window).map((combo) => ({ combo, left: combo.window - (t - prev.t) }));
  }

  reset(): void { this.last = null; }
}
