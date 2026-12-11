import { synthesize } from "./arena_audio.mjs";

self.onmessage = () => {
  const jobs = ["drop", "hold", "rotate", "move", "count", "go", "ko"].map(
    (kind) => [kind, 1],
  );
  for (let level = 1; level <= 4; level++) {
    for (const kind of ["clear", "spin", "pc"]) jobs.push([kind, level]);
  }
  jobs.push(["quad", 4]);
  for (let level = 1; level <= 12; level++) jobs.push(["combo", level]);
  for (let level = 4; level <= 12; level++) jobs.push(["charge", level]);
  for (const [kind, level] of jobs) {
    const samples = synthesize(kind, level, 48000);
    self.postMessage({ key: `${kind}/${level}`, samples }, [samples.buffer]);
  }
  self.postMessage({ done: true });
};
