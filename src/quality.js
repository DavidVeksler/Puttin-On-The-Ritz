// Lowers the render scale when frames take longer than `limit` ms and more pixels
// are the reason. Frame times move in whole refreshes, so one step may show no gain:
// the descent is judged when it ends. If the smallest frame is no faster, the CPU or
// the display sets the pace and the old scale returns. After every failed attempt to
// go back up the next one waits four times longer, so the scale does not oscillate.
export function quality({ limit, floor = 0.6, step = 0.77, sample = 45 }) {
  let scale = 1,
    patience = 10, // calm samples before the next attempt to go up
    start, // scale and frame time before the descent under way
    raised = false,
    calm = 0,
    failures = 0,
    times = [];
  const set = (value) => {
    const changed = value !== scale;
    scale = value;
    return changed;
  };
  return {
    get scale() {
      return scale;
    },
    // Takes the time since the last frame. Returns true when the scale has changed.
    frame(ms) {
      if (failures > 1) return false;
      if (ms > 250) {
        times = [];
        return false;
      }
      if (times.push(ms) < sample) return false;
      const median = times.sort((a, b) => a - b)[sample >> 1];
      times = [];
      if (median > limit) {
        calm = 0;
        if (raised) {
          raised = false;
          patience *= 4;
          return set(Math.max(floor, scale * step));
        }
        if (scale > floor) {
          start ??= { scale, median };
          return set(Math.max(floor, scale * step));
        }
        const helped = !start || median < start.median * 0.92;
        const back = start?.scale;
        start = undefined;
        if (helped) return false;
        failures++;
        return set(back);
      }
      start = undefined;
      raised = false;
      if (++calm < patience || scale === 1) return false;
      calm = 0;
      raised = true;
      return set(Math.min(1, scale / step));
    },
  };
}
