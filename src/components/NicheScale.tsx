export const levels = [
  { name: "Surface Level", value: .1, examples: "Hollow Knight · FTL" },
  { name: "Between Rocks", value: .3, examples: "Psychonauts · Machinarium" },
  { name: "Caverns", value: .5, examples: "Uplink · Gemini Rue" },
  { name: "Hidden Gems", value: .7, examples: "Darwinia · Nexus" },
  { name: "Buried Treasure", value: .9, examples: "qrth-phyl · Sliding Blocks" },
];

export function NicheScale({ index, onChange }: { index: number; onChange: (value: number) => void }) {
  return <fieldset className="niche-scale">
    <legend>How deep should we look?</legend>
    <p>Move deeper for less familiar recommendations.</p>
    <div className="scale-layout">
      <div className="shaft" aria-hidden="true"><span style={{ height: `${index * 25}%` }} /></div>
      <div className="level-list">
        {levels.map((level, i) => <label className={i === index ? "active" : ""} key={level.name}>
          <input type="radio" name="niche" value={i} checked={i === index} onChange={() => onChange(i)} />
          <span className="level-marker" aria-hidden="true" />
          <span><strong>{level.name}</strong><small>{level.examples}</small></span>
        </label>)}
      </div>
    </div>
  </fieldset>;
}
