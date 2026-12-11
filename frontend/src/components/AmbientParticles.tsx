import { useEffect, useRef, useState, type CSSProperties } from "react";

const points = [
  [4, 17], [11, 73], [19, 38], [27, 88], [35, 12], [43, 61], [51, 27],
  [58, 82], [66, 46], [73, 9], [81, 69], [89, 31], [95, 84], [7, 49],
  [31, 23], [55, 94], [77, 55], [92, 13], [15, 9], [23, 65], [39, 76],
  [47, 17], [63, 7], [69, 89], [84, 42], [97, 58], [2, 91], [50, 52],
];

export function AmbientParticles({
  sweepId,
  direction,
}: {
  sweepId: number;
  direction: "left" | "right";
}) {
  type SparkLayer = {
    id: number;
    direction: "left" | "right";
    phase: "idle" | "enter" | "exit";
  };
  const [layers, setLayers] = useState<SparkLayer[]>([
    { id: sweepId, direction, phase: "idle" },
  ]);
  const previousSweep = useRef(sweepId);

  useEffect(() => {
    if (previousSweep.current === sweepId) return;
    previousSweep.current = sweepId;

    setLayers((current) => [
      ...current.map((layer) => ({ ...layer, direction, phase: "exit" as const })),
      { id: sweepId, direction, phase: "enter" },
    ]);

    const cleanup = window.setTimeout(() => {
      setLayers([{ id: sweepId, direction, phase: "idle" }]);
    }, 980);
    return () => window.clearTimeout(cleanup);
  }, [direction, sweepId]);

  return (
    <>
      {layers.map((layer) => <div key={layer.id} className="spark-field" aria-hidden="true">
        {points.map(([left, top], index) => {
        const style = {
          left: `${left}%`,
          top: `${top}%`,
          "--spark-delay": `${120 + ((index * 37) % 61)}ms`,
          "--spark-slide-time": `${500 + ((index * 71) % 221)}ms`,
          "--spark-idle-time": `${5.8 + ((index * 43) % 41) / 10}s`,
          "--spark-idle-delay": `${-((index * 73) % 600) / 100}s`,
          "--spark-x0": `${-9 + ((index * 17) % 19)}px`,
          "--spark-y0": `${-8 + ((index * 13) % 17)}px`,
          "--spark-x1": `${-17 + ((index * 23) % 35)}px`,
          "--spark-y1": `${-18 + ((index * 29) % 37)}px`,
          "--spark-x2": `${-14 + ((index * 31) % 29)}px`,
          "--spark-y2": `${-22 + ((index * 19) % 45)}px`,
        } as CSSProperties;
        const tone = index % 5 === 2
          ? "spark-secondary"
          : index % 5 === 4
            ? "spark-third"
            : "spark-primary";

          const motion = layer.phase === "idle"
            ? ""
            : `spark-${layer.phase}-${layer.direction}`;
          return (
          <span
            className={`spark-anchor ${motion}`}
            style={style}
            key={index}
          >
            <span className={`spark-core ${tone}`} />
          </span>
        );
        })}
      </div>)}
    </>
  );
}
