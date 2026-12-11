import { describe,it,expect } from 'vitest';
import { nicheScore,researchRoute,sortedScores } from './metrics';
import { results, sources, sourceUrl } from './data';
describe('research data and calculations',()=>{
  it('uses the production niche formula',()=>{expect(nicheScore(.8,.7,.7,.35)).toBeCloseTo(.87);expect(nicheScore(.8,.7,0,0)).toBe(.8);expect(nicheScore(.8,.7,1,1)).toBeCloseTo(.7)});
  it('resolves research pages',()=>{expect(researchRoute('/research/')).toBe('');expect(researchRoute('/research/gameplay')).toBe('gameplay');expect(researchRoute('/research/unknown')).toBe('not-found')});
  it('sorts without mutating inputs',()=>{const xs=[1,3,2];expect(sortedScores(xs,x=>x)).toEqual([3,2,1]);expect(xs).toEqual([1,3,2])});
  it('preserves benchmark counts and anchors',()=>{expect(results.metadata).toHaveLength(6);expect(results.interests).toHaveLength(15);expect(results.feedback).toHaveLength(24);expect(results.niche).toHaveLength(108);expect(results.snapshots).toHaveLength(50);expect(results.metadata.find(r=>r.method==='tags_uniform')?.ndcg_at_k).toBeCloseTo(.5243087127399488,12)});
  it('contains symmetric seven-game galleries',()=>{for(const key of ['raw','centered','zero','logistic'] as const){const rows=results[key] as unknown as Array<Record<string,string|number>>;expect(rows).toHaveLength(7);for(const a of rows){for(const b of rows)expect(Number(a[String(b.game_id)])).toBeCloseTo(Number(b[String(a.game_id)]),10)}}});
  it('pins sources',()=>{for(const key of Object.keys(sources) as Array<keyof typeof sources>){expect(sourceUrl(key)).toContain('ce7f9687f94f3531c82cc53ff87a3747f114249e');expect(sources[key].blob).toMatch(/^[a-f0-9]{40}$/)}});
});
