// Every look at held instants: node scripts/inspect/faults.mjs [--quick] [--check | --accept] [--models folder] [--out file.json] [id ...]
// --check fails where a look has got worse than limits.json, --accept writes what is there now as the limits.
// Four sides, all stages of the walk and all four levels of detail. Numbers are thousandths of the figure's pixels.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import wardrobe from "../../assets/runway.json" with { type: "json" };
import { openBench } from "./open.mjs";
const args = process.argv.slice(2),
  take = (name) => {
    const i = args.indexOf(name);
    return i < 0 ? undefined : args.splice(i, 2)[1];
  };
const models = take("--models"),
  out = take("--out"),
  quick = args.includes("--quick"),
  ids = args.filter((a) => !a.startsWith("--"));
/** [stage, points of its span, levels]. The street and the runway are whole strides. */
export const plan = quick
  ? [
      ["street", [0, 0.25, 0.5, 0.75], [0]],
      ["blend", [0.4, 0.6], [0]],
      ["runway", [0, 0.25, 0.5, 0.75], [0, 1, 3]],
      ["pause", [0.5], [0]],
      ["exit", [0.8], [0]],
    ]
  : [
      [
        "street",
        [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
        [0, 1, 2, 3],
      ],
      [
        "runway",
        [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875],
        [0, 1, 2, 3],
      ],
      ["blend", [0.2, 0.4, 0.6, 0.8], [0, 1]],
      ["slowing", [0.3, 0.6, 0.9], [0]],
      ["pause", [0.2, 0.8], [0]],
      ["pivot", [0.2, 0.5, 0.8], [0]],
      ["exit", [0.3, 0.6, 1], [0]],
      ["leaving", [0.2, 0.5, 0.8], [0, 1, 2]],
    ];
export async function measure(list, options = {}) {
  const rows = [],
    todo = [...list];
  // Several pages at once; each holds one person at a time.
  await Promise.all(
    Array.from({ length: Math.min(4, todo.length) }, async () => {
      const bench = await openBench({ flat: true, models: options.models });
      for (let id; (id = todo.shift());)
        rows.push(
          ...(await bench.page.evaluate(
            async ([id, plan]) => {
              const out = [];
              for (const [stage, points, levels] of plan)
                for (const level of levels)
                  for (const at of points)
                    for (const view of ["front", "left", "back", "right"])
                      out.push({
                        id,
                        stage,
                        at,
                        view,
                        ...(await bench.faults({ id, stage, at, view, level })),
                      });
              return out;
            },
            [id, options.plan ?? plan],
          )),
        );
      await bench.close();
    }),
  );
  return rows;
}
export const summary = (rows) =>
  Object.fromEntries(
    Object.keys(wardrobe)
      .map((id) => [id, rows.filter((r) => r.id === id)])
      .filter(([, r]) => r.length)
      .map(([id, r]) => [
        id,
        Object.fromEntries(
          ["skin", "gap", "inside"].map((k) => {
            const worst = r.reduce((a, b) => (b[k] > a[k] ? b : a));
            return [
              k,
              {
                worst: worst[k],
                mean: +(r.reduce((s, q) => s + q[k], 0) / r.length).toFixed(2),
                shots: r.filter((q) => q[k] > 0.3).length,
                at: `${worst.stage} ${worst.at} ${worst.view} lod${worst.level}`,
              },
            ];
          }),
        ),
      ]),
  );
if (process.argv[1]?.endsWith("faults.mjs")) {
  const rows = await measure(ids.length ? ids : Object.keys(wardrobe), {
    models,
  });
  for (const [id, s] of Object.entries(summary(rows)))
    console.log(
      id.padEnd(18),
      ["skin", "gap", "inside"]
        .map(
          (k) =>
            `${k} ${String(s[k].worst).padStart(6)} mean ${String(s[k].mean).padStart(5)} (${s[k].at})`,
        )
        .join(" | "),
    );
  if (out) {
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, JSON.stringify(rows));
  }
  const file = new URL("limits.json", import.meta.url),
    now = summary(rows);
  if (args.includes("--accept"))
    writeFileSync(
      file,
      JSON.stringify(
        {
          ...JSON.parse(readFileSync(file, "utf8")),
          faults: Object.fromEntries(
            Object.entries(now).map(([id, s]) => [
              id,
              Object.fromEntries(
                Object.entries(s).map(([k, v]) => [k, [v.worst, v.mean]]),
              ),
            ]),
          ),
        },
        null,
        1,
      ) + "\n",
    );
  if (args.includes("--check")) {
    // One GPU draws an edge a little differently from the next: a quarter more, and half a thousandth, is no change.
    const { faults } = JSON.parse(readFileSync(file, "utf8")),
      worse = [];
    for (const [id, s] of Object.entries(now))
      for (const [k, [worst, mean]] of Object.entries(faults[id] ?? {}))
        if (s[k].worst > worst * 1.25 + 1.5 || s[k].mean > mean * 1.25 + 0.5)
          worse.push(
            `${id}: ${k} ${s[k].worst} (mean ${s[k].mean}) at ${s[k].at}; the limit is ${worst} (mean ${mean})`,
          );
    if (worse.length) {
      console.error("Clothes got worse:\n  " + worse.join("\n  "));
      process.exitCode = 1;
    } else console.log("Clothes hold: no look is worse than its limits.");
  }
}
