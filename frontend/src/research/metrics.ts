export function nicheScore(similarity: number, niche: number, target: number, weight: number) {
  return (1 - weight) * similarity + weight * (1 - Math.abs(niche - target));
}
export function researchRoute(path: string) {
  const slug = path.replace(/\/+$/, '').split('/').slice(2).join('/');
  return ['', 'metadata', 'gameplay', 'preferences', 'niche', 'reproducibility'].includes(slug) ? slug : 'not-found';
}
export function sortedScores<T>(items: T[], score: (item: T) => number) { return [...items].sort((a,b)=>score(b)-score(a)); }
