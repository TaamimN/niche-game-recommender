import {describe,it,expect} from 'vitest';
import {means,cosine} from './GameAggregation';
import {archive} from './aggregationArchive';
import {archivedSample} from './archivedSample';
import {results} from './data';
describe('portable game aggregation',()=>{
 it('averages each classifier column',()=>expect(means([[.2,.4],[.4,.8]])).toEqual([.30000000000000004,.6000000000000001]));
 it('handles signed cosine and zero vectors',()=>{expect(cosine([1,0],[1,0])).toBeCloseTo(1);expect(cosine([1,0],[-1,0])).toBeCloseTo(-1);expect(cosine([0,0],[1,0])).toBeNull()});
 it('keeps media out of the cached sample and reproduces its classifier scores',()=>{expect(archivedSample.frames).toHaveLength(6);const rows=archivedSample.frames.map(f=>{expect(f.image).toBe('');expect(f.embedding).toHaveLength(512);return archive.labels.map(l=>{const p=f.labels.find(r=>r.label===l);if(!p||p.score===null||!p.weights||p.bias===undefined)throw Error('Missing trained classifier');const z=f.embedding.reduce((s,v,i)=>s+v*p.weights![i],p.bias);expect(1/(1+Math.exp(-z))).toBeCloseTo(p.score,10);return p.score;})});means(rows).forEach((v,i)=>expect(v).toBeCloseTo(archivedSample.mean[i],10));});
 it('matches all 49 archived cosine similarities',()=>{const matrix=results.logistic as unknown as Array<Record<string,string|number>>;for(const a of archive.profiles){for(const b of archive.profiles){const r=matrix.find(x=>x.game_id===a.id);expect(r).toBeDefined();expect(cosine(a.scores.map(v=>v-.5),b.scores.map(v=>v-.5))).toBeCloseTo(Number(r![b.id]),8)}}});
});
