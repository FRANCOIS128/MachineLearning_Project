// Inference for the numeric-split, multiclass XGBoost format in export_model.py.
async function modelBytes() {
  const url = new URL("./model.bin", import.meta.url);
  if (url.protocol === "file:" && globalThis.process?.versions?.node) {
    const { readFile } = await import("node:fs/promises");
    return readFile(url);
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error("Unable to load the travel model.");
  return new Uint8Array(await response.arrayBuffer());
}

function transform(values, { schema, means, scales, defaults }) {
  const hhsize = Number(values.hhsize);
  const totalvehs = Number(values.totalvehs);
  if (!(hhsize > 0 && totalvehs >= 0 && Number.isFinite(hhsize) && Number.isFinite(totalvehs))) {
    throw new Error("Enter a positive household size and a nonnegative vehicle count.");
  }
  const row = { hhsize, totalvehs, veh_per_capita: totalvehs / hhsize };
  const features = Object.keys(schema.numeric).map((name, i) =>
    Math.fround((row[name] - means[i]) / scales[i])
  );
  Object.entries(schema.categorical).forEach(([name, options], i) => {
    const value = values[name] ?? defaults[i];
    // The fitted encoder drops the first category and ignores unknown values.
    for (let j = 1; j < options.length; j++) features.push(Number(options[j] === value));
  });
  return features;
}

export async function loadModel() {
  const bytes = await modelBytes();
  const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const text = new TextDecoder();
  if (text.decode(bytes.subarray(0, 4)) !== "VST2") throw new Error("Invalid travel model.");
  const start = 8 + data.getUint32(4, true);
  const meta = JSON.parse(text.decode(bytes.subarray(8, start)));

  function predict(values) {
    const features = transform(values, meta);
    const margins = Float32Array.from(meta.base);
    for (let offset = start; offset < bytes.length;) {
      const group = bytes[offset];
      const count = bytes[offset + 1];
      const root = offset + 2;
      let node = root;
      while (bytes[node]) {
        const left = bytes[node];
        const feature = bytes[node + 1];
        const threshold = data.getFloat32(node + 2, true);
        node = root + 6 * (features[feature] < threshold ? left : left + 1);
      }
      margins[group] += data.getFloat32(node + 2, true);
      offset = root + 6 * count;
    }
    const max = Math.max(...margins);
    const exp = margins.map(m => Math.exp(Math.fround(m - max)));
    const total = Math.fround(exp.reduce((a, b) => a + b));
    return Object.fromEntries(meta.labels.map((label, i) => [label, Math.fround(exp[i] / total)]));
  }

  return { schema: meta.schema, predict };
}
